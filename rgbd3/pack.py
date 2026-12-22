"""Build 10 Hz two RGB + chest depth + proprioception and future-command labels from MCAP."""

from pathlib import Path
import argparse
import json
import tempfile
import os
import cv2
import numpy as np
from rgbd import TOPIC, KEY, RGB, CAMERA_BUDGET, CAMERA_TOPICS, SPLITS, SCHEMA, align, decode_depth, require
import recording as p
from wrist import decode as wrist_decode

cv2.setNumThreads(1)


def read_recording(source, scratch):
    """Select only the three requested streams, right feedback and right targets."""
    p.check_mcap_boundaries(source)
    wrist = p.CameraStream(scratch / "right.h265")
    chest = p.CameraBuffer([], [], [])
    depth = ([], [], [])
    arm, goal_times, goals = [], [], []
    topics = [p.ARM_TOPIC, p.TARGET_TOPIC, *CAMERA_TOPICS.values()]
    with source.open("rb") as stream, wrist.raw.open("wb") as hevc:
        reader = p.make_reader(stream, validate_crcs=True, decoder_factories=[p.DecoderFactory()])
        summary = reader.get_summary()
        require(summary and summary.statistics, "missing MCAP statistics")
        origin = summary.statistics.message_start_time
        for _, channel, raw, msg in reader.iter_decoded_messages(topics=topics):
            topic = channel.topic
            if topic == p.ARM_TOPIC:
                arm.append(p.parse_arm(msg, raw.log_time))
            elif topic == p.TARGET_TOPIC:
                p.parse_target(msg, raw.log_time, goal_times, goals)
            elif topic == CAMERA_TOPICS[RGB[0]]:
                chest.source_ns.append(p.stamp_ns(msg.header))
                chest.log_ns.append(raw.log_time)
                chest.payloads.append(bytes(msg.data))
            elif topic == CAMERA_TOPICS[RGB[1]]:
                wrist.add(hevc, msg, raw.log_time)
            elif topic == TOPIC:
                depth[0].append(p.stamp_ns(msg.header))
                depth[1].append(raw.log_time)
                depth[2].append((msg.format, bytes(msg.data)))
    for frames, key in [(chest.payloads, RGB[0]), (wrist.samples, RGB[1]), (depth[2], KEY)]:
        require(len(frames) > 0, "missing " + CAMERA_TOPICS[key])
    require(len(arm) >= 100 and len(goals) >= 10, "insufficient right arm feedback/commands")
    for raw_times in ([v.log_ns for v in arm], goal_times):
        require(raw_times[0] > 0 and np.all(np.diff(raw_times) > 0), "unordered feedback/commands")
    return p.Recording(
        source, origin, arm, np.asarray(goal_times, dtype=np.int64), np.vstack(goals), chest, {RGB[1]: wrist}
    ), depth


def pack(source, out, prompt, split, clip=None):
    require(split in SPLITS and prompt.strip(), "missing split or prompt")
    digest = p.sha256(source)
    name = source.parent.name
    out.mkdir(parents=True, exist_ok=True)
    target = out / (name + ".npz")
    require(not target.exists(), "refusing to overwrite " + str(target))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        r, depth = read_recording(source, tmp)
        a = np.asarray([v.log_ns for v in r.arm])
        g = r.goal_log_ns
        lo, hi = max(a[0], g[0]), min(a[-1], g[-1])
        if clip is not None:
            require(0 <= clip[0] < clip[1], "clip bounds")
            lo = max(lo, r.origin_ns + round(clip[0] * 1e9))
            hi = min(hi, r.origin_ns + round(clip[1] * 1e9))
        grid = np.arange(lo, hi + 1, 100_000_000, dtype=np.int64)
        require(len(grid) >= 15, "not enough command coverage")
        idx = np.searchsorted(a, grid, "right") - 1
        al = a[idx]
        require(np.max(grid - al) <= 50_000_000, "stale arm")
        arm = [r.arm[i] for i in idx]
        ats = np.array([v.source_ns for v in arm], np.int64)
        wts = np.array([v.wrench_ns for v in arm], np.int64)
        require(np.all((ats >= wts) & (ats - wts <= 20_000_000)), "wrench time mismatch")
        require(np.max(np.diff(ats)) < 160_000_000, "arm gap")
        it = np.searchsorted(g, al, "left")
        require(np.all(np.diff(it) > 0) and np.all(g[it] - al <= 100_000_000), "missing future command")
        q = np.array([v.joints for v in arm], np.float32)
        f = np.array([v.force for v in arm], np.float32)
        xyz = np.array([v.position for v in arm]) * 1000
        data = {
            "observation.state": q,
            "observation.force": f,
            "observation.force_valid": np.ones((len(q), 1), bool),
            "actions": r.goals[it].astype(np.float32),
            "tcp_mm": xyz,
            "arm_stamp_ns": ats,
            "arm_log_ns": al,
            "force_stamp_ns": wts,
            "target_log_ns": g[it],
            "bag_t_s": (al - r.origin_ns) / 1e9,
            "prompt": prompt,
            "split": split,
            "source_sha256": digest,
            "schema": SCHEMA,
        }
        ages = {}
        for k, budget in CAMERA_BUDGET.items():
            if k == KEY:
                stamps, logs, packets = depth
            elif k == RGB[0]:
                stamps, logs = r.chest.source_ns, r.chest.log_ns
            else:
                stamps, logs = zip(*r.streams[k].samples)
            selected, age = align(stamps, logs, ats, al, budget)
            data[k + "_stamp_ns"] = np.asarray(stamps)[selected]
            data[k + "_log_ns"] = np.asarray(logs)[selected]
            ages[k] = np.round(np.percentile(age, [50, 95, 100]) / 1e6, 3).tolist()
            if k == KEY:
                frames, ratios = zip(*(decode_depth(*packets[i]) for i in selected))
                data[k] = np.stack(frames)
                data["depth_valid_ratio"] = np.array(ratios, np.float32)
            elif k == RGB[0]:
                data[k] = np.stack(
                    [
                        p.letterbox_rgb(
                            cv2.imdecode(np.frombuffer(r.chest.payloads[i], np.uint8), cv2.IMREAD_COLOR)
                        )
                        for i in selected
                    ]
                )
            else:
                _, data[k], _ = wrist_decode(r.streams[k], tmp, r.origin_ns, selected)
        require(
            all(
                np.isfinite(data[k]).all()
                for k in ["observation.state", "observation.force", "actions", "tcp_mm"]
            ),
            "nonfinite feedback",
        )
        require(p.sha256(source) == digest, "MCAP changed during processing")
        from inspect_packs import validate

        validate(data, target.name)
        with tempfile.TemporaryDirectory(dir=out) as dest:
            path = Path(dest) / "packed.npz"
            np.savez_compressed(path, **data)
            os.link(path, target)
        return dict(
            file=target.name,
            frames=len(grid),
            split=split,
            sha256=digest,
            age_ms_p50_p95_max=ages,
            min_depth_valid=round(float(min(ratios)), 4),
            max_target_wait_ms=float(max(g[it] - al) * 1e-6),
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("recordings", type=Path, nargs="+")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--split", choices=SPLITS, default="pilot")
    ap.add_argument("--clip", nargs=2, type=float, help="start, end in seconds from MCAP origin")
    args = ap.parse_args()
    bad = 0
    for rec in args.recordings:
        try:
            files = list(rec.glob("*.mcap")) if rec.is_dir() else [rec]
            require(len(files) == 1, "expected one complete MCAP in " + str(rec))
            report = pack(files[0], args.out, args.prompt, args.split, args.clip)
            print("PACKED", json.dumps(report, ensure_ascii=False))
        except Exception as exc:
            print("REVIEW", rec, repr(exc))
            bad += 1
    raise SystemExit(2 if bad else 0)
