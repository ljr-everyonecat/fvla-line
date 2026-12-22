"""Paired off-device force experiments. Only the simulated plant accepts commands."""

import argparse
import csv
from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path
import numpy as np

from force_scan import ForceSample, Pose, PoseSample, ScanPhase, ForceScanConfig, axial_delta
from line_demo import LineDemo

DT = 0.005
Q = (0.0, 0.0, 0.0, 1.0)
ZERO = (0.0, 0.0, 0.0)
LENGTH = 100  # mm, 100 nominal targets at 10 Hz


def bench_config():
    """Illustrative virtual fixture only. These are NOT RealBot motion limits."""
    return ForceScanConfig(
        target_min_n=3,
        target_max_n=8,
        contact_on_n=1.0,
        contact_off_n=0.3,
        hard_limit_n=10.0,
        max_force_age_s=0.02,
        max_pose_age_s=0.02,
        max_tick_gap_s=0.02,
        max_sample_skew_s=0.02,
        max_approach_m=0.025,
        max_correction_m=0.017,
        max_retract_m=0.021,
        max_normal_speed_m_s=0.008,
        gain_m_s_per_n=0.003,
        contact_confirm_s=0.03,
        settle_s=0.9,
        contact_loss_s=0.08,
        approach_timeout_s=4,
        settle_timeout_s=4,
        scan_timeout_s=16,
        retract_timeout_s=4,
        max_tangential_step_m=0.002,
        max_tangent_speed_m_s=0.010,
        max_orientation_step_rad=0.015,
        max_transverse_force_n=3,
        max_moment_nm=1,
        max_position_error_m=0.001,
        max_command_step_m=0.0001,
        max_tangential_travel_m=0.102,
    )


def pose(x, z):
    return Pose((x * 0.001, 0.0, z * 0.001), Q)


def packet(t, x, z, f):
    return PoseSample(t, pose(x, z)), ForceSample(t, (0.0, 0.0, -f), ZERO)


def mock_fk(joints):
    # Only the first two coordinates encode simulated X and Z (in m).
    return pose(joints[0] * 1000, joints[1] * 1000)


@dataclass(frozen=True)
class Scene:
    name: str
    amplitude_mm: float
    stiffness_n_mm: float
    delay_ticks: int

    def force(self, x, z):
        height = self.amplitude_mm * math.sin(2 * math.pi * x / 50)
        return self.stiffness_n_mm * max(0.0, z - 2.0 - height)


SCENES = (
    Scene("flat", 0, 1, 1),
    Scene("soft", 4, 0.8, 2),
    Scene("ripple", 3.5, 1, 2),
    Scene("firm", 2.5, 1.4, 3),
)


class SyntheticPolicy:
    """Interface fixture, no learned weights."""

    def __init__(self, path):
        self.path = path

    def predict(self, observation):
        return self.path


def simulate(scene, *, fault=None):
    """A follows the same nominal path at ideal flat depth. B uses the demo bridge."""
    cfg = bench_config()
    hover = [packet(i * DT, 0, 0, 0) for i in range(-150, -2)]
    commands = []
    stops = []

    def send(target):
        commands.append(target)
        return True

    def stop():
        stops.append(True)
        return True

    demo = LineDemo(cfg, hover, 0.0, mock_fk, send, stop, max_policy_age_s=0.18)
    # Fixed nominal depth would yield exactly 5.5 N on this material if the surface were flat.
    depth = 2 + 5.5 / scene.stiffness_n_mm
    samples = []
    cursor = 0
    delay = []
    last_cursor = -1
    last_advance = -1.0
    last_submit = -1.0
    x = z = 0.0
    finish = False
    rng = np.random.default_rng(1222)
    for i in range(1, 6001):
        t = i * DT
        true = scene.force(x, z)
        delay.append(true + rng.normal(0, 0.025))
        prior = demo.controller.phase
        scan = prior == ScanPhase.SCAN
        # The fixture emits synthetic action chunks, never a trained policy.
        pre = prior in (ScanPhase.APPROACH, ScanPhase.SETTLE)
        due = last_cursor != cursor and (cursor == 0 or t - last_advance >= 0.095)
        if (pre and t - last_submit >= 0.095) or (scan and cursor < LENGTH and due and fault != "policy"):
            path = np.zeros((10, 7))
            path[:, 0] = np.minimum(LENGTH, cursor + np.arange(1, 11)) * 0.001
            path[:, 1] = depth * 0.001
            if pre:
                path[:, 0] = 0
            else:
                last_cursor = cursor
            demo.infer(
                SyntheticPolicy(path),
                {"observation.force_valid": np.array([True])},
                t,
                clock=lambda: t,
                valid_steps=min(10, LENGTH - cursor),
            )
            last_submit = t
        finish = finish or (cursor == LENGTH and x >= LENGTH - 0.01)
        measured, _ = packet(t, x, z, true)
        j = max(0, len(delay) - 1 - scene.delay_ticks)
        stamp = (j + 1) * DT
        f = delay[j]
        if i <= scene.delay_ticks:
            stamp = t - scene.delay_ticks * DT
        if scan and fault == "overload":
            f = 12
        if scan and fault == "lost":
            f = 0
        if scan and fault == "stale":
            stamp = t - 0.2
        result = demo.tick(t, measured, ForceSample(stamp, (0.0, 0.0, -f), ZERO), finish=finish)
        if scan and not finish:
            samples.append((t, x, z, true))
        if result.consume_nominal:
            cursor += 1
            last_advance = t
        if result.phase in (ScanPhase.DONE, ScanPhase.STOPPED):
            break
        # First-order response of a position servo. Never read controller state to move the plant.
        cx, _, cz = commands[-1].position_m
        x += 0.4 * (1000 * cx - x)
        z += 0.4 * (1000 * cz - z)
    summary = demo.summary()
    # Evaluate actual spring force, not the noisy/delayed input. Keep pauses in the denominator.
    rows = []
    for t, x0, z0, b in samples:
        a = scene.force(x0, depth)
        rows.append(dict(time_s=t, x_mm=x0, z_mm=z0, open_n=a, closed_n=b))

    def score(key):
        v = np.array([r[key] for r in rows])
        return (
            dict(
                in_band_pct=round(float(100 * np.mean((v >= 3) & (v <= 8))), 3),
                peak_n=round(float(v.max()), 3),
                min_n=round(float(v.min()), 3),
                mean_absolute_error_n=round(float(np.mean(abs(v - 5.5))), 3),
            )
            if len(v)
            else None
        )

    summary.update(
        scene=asdict(scene),
        open_loop=score("open_n"),
        closed_loop=score("closed_n"),
        stopped_ack=len(stops) == 1,
        endpoint_mm=x,
        released=bool(scene.force(x, z) == 0),
    )
    summary["passed"] = bool(
        summary["completed"]
        and summary["stopped_ack"]
        and summary["released"]
        and summary["active"]
        and summary["waypoints"] == LENGTH
        and abs(x - LENGTH) < 0.01
        and summary["pressure_pass"]
        and summary["closed_loop"]["in_band_pct"] >= 80
    )
    if summary["passed"]:
        demo.check_completion(True)
    return summary, rows, demo.trace


def save_csv(path, rows):
    if rows:
        with path.open("x", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def shadow(args):
    from force_qc import samples, assess

    cfg = bench_config()
    rows = samples(args.recording)
    qc = assess(rows, args.hover, args.sweep)
    # Recorded action cannot change in response. Do not integrate hypothetical movements.
    stamps = rows[:, 0] / 1e9
    selected = np.flatnonzero((stamps >= args.sweep[0]) & (stamps < args.sweep[1]))
    trace = []
    for i in selected:
        force = rows[i, 3] - qc["baseline_n"]
        dt = stamps[i] - stamps[i - 1]
        try:
            delta = axial_delta(cfg, force, dt) * 1000
            if force < cfg.contact_off_n:
                delta = 0.0
            state = "inward" if delta > 0 else "outward" if delta < 0 else "hold"
        except ValueError:
            state = "block"
            delta = None
        trace.append(dict(bag_s=stamps[i], pressure_n=force, requested_mm=delta, state=state))
    counts = {k: sum(r["state"] == k for r in trace) for k in ("inward", "outward", "hold", "block")}
    save_csv(args.out / "hypothetical.csv", trace)
    return dict(
        mode="recorded_force_direction_only",
        motion_commands=0,
        recording=args.recording.name,
        actual_qc=qc,
        requests=counts,
        closed_loop_verified=False,
    )


def main():
    parser = argparse.ArgumentParser(description="离线力控验证，不连接机器人，参数仅用于仿真。")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--recording", type=Path)
    parser.add_argument("--kinematics", type=Path)
    parser.add_argument("--hover", type=float, nargs=2)
    parser.add_argument("--sweep", type=float, nargs=2)
    a = parser.parse_args()
    if bool(a.recording) != bool(a.hover) or bool(a.recording) != bool(a.sweep):
        parser.error("回放必须同时指定 --recording --hover --sweep")
    a.out.mkdir(exist_ok=False, parents=True)
    if a.recording:
        report = shadow(a)
        if a.kinematics:
            from probe_fk import audit

            report["fk"] = audit(json.loads(a.kinematics.read_text()), a.recording)
            print("FK 核验", report["fk"])
        print("历史数据，只核对调节方向，不能证明实机控力", report["requests"], report["actual_qc"]["review"])
        success = (
            not report["actual_qc"]["review"]
            and not report["requests"]["block"]
            and report["actual_qc"]["pressure_fraction_pass"]
        )
    else:
        report = dict(
            mode="spring_simulation_only",
            motion_commands=0,
            dt_s=DT,
            settings=asdict(bench_config()),
            cases=[],
        )
        for scene in SCENES:
            result, rows, trace = simulate(scene)
            report["cases"].append(result)
            save_csv(a.out / (scene.name + "-ab.csv"), rows)
            save_csv(a.out / (scene.name + "-trace.csv"), trace)
            print(
                scene.name,
                "固定深度 / 闭环 3–8 N 时间占比",
                *[
                    str((result[k] or {}).get("in_band_pct", "无")) + "%"
                    for k in ("open_loop", "closed_loop")
                ],
                "通过" if result["passed"] else "未通过",
                result["reason"] or "",
            )
        report["stress"] = []
        for scene, fault in [
            (Scene("steep", 7, 1, 3), None),
            (Scene("lag", 3, 1, 6), None),
            *((SCENES[0], k) for k in ("lost", "overload", "policy", "stale")),
        ]:
            run, _, trace = simulate(scene, fault=fault)
            name = fault or scene.name
            save_csv(a.out / (name + "-stop.csv"), trace)
            run["fault"] = name
            report["stress"].append(run)
            print("边界测试", name, run["reason"] or "未停")
        success = all(r["passed"] for r in report["cases"]) and all(
            r["stopped_ack"] and r["reason"] and not r["passed"] for r in report["stress"]
        )
    (a.out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
