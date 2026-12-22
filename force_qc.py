#!/usr/bin/env python3
"""Read-only RealBot01 single-volume MCAP axial force check. No device APIs."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np

import os

ROOT = Path(__file__).resolve().parent
INBOX = Path(os.environ.get("FVLA_INBOX", ROOT / "datasets"))


def need(ok, message):
    if not ok:
        raise ValueError(message)


def samples(directory):
    sys.path.insert(0, str(ROOT / "rgbd3"))
    import recording as p

    bags = list(directory.glob("*.mcap"))
    need(
        len(bags) == 1 and (directory / "metadata.yaml").is_file(),
        "请选含 metadata.yaml 和单个 MCAP 的时间戳目录，暂不处理分卷",
    )
    p.check_mcap_boundaries(bags[0])
    rows = []
    with bags[0].open("rb") as f:
        r = p.make_reader(f, validate_crcs=True, decoder_factories=[p.DecoderFactory()])
        origin = r.get_summary().statistics.message_start_time
        for _, _, m, d in r.iter_decoded_messages(topics=[p.ARM_TOPIC]):
            v = p.parse_arm(d, m.log_time)
            o = d.pose.orientation
            quat = np.array([o.x, o.y, o.z, o.w], float)
            axis = p._tool_axis(quat / np.linalg.norm(quat))
            rows.append(
                [
                    m.log_time - origin,
                    v.wrench_ns - origin,
                    v.source_ns - origin,
                    v.compression_n,
                    *axis,
                    *(1000 * v.position),
                ]
            )
    return np.asarray(rows, dtype=np.float64)


def assess(rows, hover, sweep):
    need(
        rows.ndim == 2 and rows.shape[1] == 10 and len(rows) > 2 and np.isfinite(rows).all(),
        "右臂记录缺失或异常",
    )
    a, b, c, d = [round(x * 1e9) for x in (*hover, *sweep)]
    t = rows[:, 0].astype(np.int64)
    need(0 <= a < b <= c < d and b - a >= 500_000_000, "需要先悬空至少 0.5 秒，再扫查，两个窗口不能重叠")
    need(t[0] <= a and d <= t[-1] and np.all(np.diff(t) > 0), "窗口超出右臂记录或时间倒退")

    def window(start, end):
        dt = np.maximum(0, np.minimum(t[1:], end) - np.maximum(t[:-1], start))
        ix = np.flatnonzero(dt > 0)
        need(len(ix) >= 2 and int(dt.sum()) == end - start, "区间没有完整右臂读数")
        part = rows[ix[0] : ix[-1] + 2, :3]
        gaps = np.diff(part, axis=0)
        need(np.all(gaps > 0) and np.max(gaps) <= 20_000_000, "窗口内时戳重复、倒退或间隔超过 20 ms，需复核")
        need(np.max(np.abs(part[:, 2] - part[:, 1])) <= 20_000_000, "力与姿态消息头差超过 20 ms，需复核")
        return rows[ix], dt[ix]

    h, _ = window(a, b)
    s, dt = window(c, d)
    bias = float(np.median(h[:, 3]))
    f = s[:, 3] - bias
    axis = np.mean(h[:, 4:7], axis=0)
    need(np.linalg.norm(axis) > 0.9, "基线姿态变化过大")
    angle = np.degrees(np.arccos(np.clip(np.vstack([s, h])[:, 4:7] @ (axis / np.linalg.norm(axis)), -1, 1)))
    path = s[:, 7:10]
    vec = path[-1] - path[0]
    length = np.linalg.norm(vec)
    band = (f >= 3) & (f <= 8)
    duration = int(dt[band].sum())
    flags = []
    if angle.max() > 5:
        flags.append("与基线轴向夹角超过 5°")
    if np.ptp(h[:, 3]) > 0.5:
        flags.append("基线力峰峰值超过 0.5 N")
    if np.max(np.linalg.norm(h[:, 7:] - h[0, 7:], axis=1)) > 2:
        flags.append("悬空窗口位置漂移超过 2 mm")
    if length < 1:
        flags.append("端点几乎重合，检查是否选中了静止段")
    if (f > 8).any():
        flags.append("存在超过 8 N 的读数，请复看峰值")
    if np.median(f) < 0:
        flags.append("压紧量中位数为负，核对方向和基线")
    return dict(
        pressure_fraction_pass=bool(duration * 5 >= 4 * (d - c)),
        review=flags,
        hover_s=hover,
        sweep_s=sweep,
        samples=len(s),
        baseline_n=bias,
        duration_s=(d - c) / 1e9,
        in_band_s=duration / 1e9,
        below_s=int(dt[f < 3].sum()) / 1e9,
        above_s=int(dt[f > 8].sum()) / 1e9,
        in_band_pct=duration * 100 / (d - c),
        peak_n=float(f.max()),
        peak_bag_s=float(s[f.argmax(), 0] / 1e9),
        min_n=float(f.min()),
        max_axis_change_deg=float(angle.max()),
        displacement_mm=float(length),
        p95_chord_deviation_mm=float(
            np.percentile(np.linalg.norm(np.cross(path - path[0], vec / length), axis=1), 95)
        )
        if length >= 1
        else None,
    )


def main():
    p = argparse.ArgumentParser(description="在 A6000 离线核对探头轴向力。时间均为 MCAP 起点后的秒数。")
    p.add_argument("recording", help="时间戳目录名或完整目录路径")
    p.add_argument("--hover", required=True, nargs=2, type=float, metavar=("开始秒", "结束秒"))
    p.add_argument("--sweep", required=True, nargs=2, type=float, metavar=("开始秒", "结束秒"))
    p.add_argument("--out", type=Path, help="可选，保存新 JSON，不覆盖")
    args = p.parse_args()
    directory = Path(args.recording).expanduser()
    if not directory.is_absolute():
        directory = INBOX / directory
    try:
        r = assess(samples(directory), args.hover, args.sweep)
        r["directory"] = str(directory.resolve())
        if args.out:
            with args.out.open("x", encoding="utf-8") as f:
                json.dump(r, f, ensure_ascii=False, indent=2, allow_nan=False)
        status = "达到" if r["pressure_fraction_pass"] else "未达到"
        print(
            f"轴向力时间占比{status}要求  {r['in_band_pct']:.3f}%  ({r['in_band_s']:.3f}/{r['duration_s']:.3f} 秒)"
        )
        print(
            f"低于 3 N 共 {r['below_s']:.3f} 秒，高于 8 N 共 {r['above_s']:.3f} 秒，峰值 {r['peak_n']:.3f} N 在 {r['peak_bag_s']:.3f} 秒"
        )
        print(
            f"悬空基线 {r['baseline_n']:.3f} N，轴向最大变化 {r['max_axis_change_deg']:.2f}°，记录位置端点间距 {r['displacement_mm']:.1f} mm。只判力占比，仍须核对轨迹、卸载和数据完整性。"
        )
        for flag in r["review"]:
            print("需复核", flag)
        return 2 if not r["pressure_fraction_pass"] else int(bool(r["review"]))
    except Exception as exc:
        print("未完成检查", str(exc), file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
