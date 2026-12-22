"""Right-arm ROS subscriber only. Never starts any kind of controller or publisher."""

import argparse
from collections import deque
import json
from pathlib import Path
import threading
import time

import numpy as np

from force_lab import bench_config
from line_demo import baseline, feedback


def check_stream(frames, wall_ns, start_wall, start_mono):
    # ROS wall time and monotonic are compared only within this short recording.
    # A consistent mapping says nothing about actual sensor latency before stamping.
    if len(frames) < 2 or abs((wall_ns - start_wall) - (time.monotonic_ns() - start_mono)) > 2_000_000:
        raise ValueError("no stable local clock or insufficient feedback")
    return summarize(frames, wall_ns)


def summarize(frames, wall_ns):
    cfg = bench_config()

    def relative(ns):
        return (ns - wall_ns) / 1e9

    pairs = [feedback(f, relative) for f in frames]
    stamps = np.array([[f.source_ns, f.wrench_ns, f.arrival_ns] for f in frames], dtype=np.int64)
    if len(stamps) < 2 or np.any(np.diff(stamps, axis=0) <= 0):
        raise ValueError("not enough frames or non-increasing stamps")
    age = (stamps[:, 2, None] - stamps[:, :2]) / 1e6
    gaps = np.diff(stamps, axis=0) / 1e6
    if (
        age.min() < 0
        or age.max() > 1000 * min(cfg.max_force_age_s, cfg.max_pose_age_s)
        or gaps.max() > 1000 * cfg.max_tick_gap_s
    ):
        raise ValueError(
            f"timing needs review: age {age.min():.2f}..{age.max():.2f} ms, max gap {gaps.max():.2f} ms"
        )
    pose, bias = baseline(pairs, 0.0, cfg)
    return dict(
        mode="read_only_hover",
        messages=len(frames),
        duration_s=(stamps[-1, 0] - stamps[0, 0]) / 1e9,
        max_gap_ms=float(gaps.max()),
        max_header_age_ms=float(age.max()),
        hover_bias_projection_n=bias.tolist(),
        tcp_m=pose.position_m,
        motion_commands=0,
        hardware_authorized=False,
    )


def main():
    ap = argparse.ArgumentParser(description="只读悬空检查。仅在已确认静止、无接触、探头朝向扫查面时使用。")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    import ros_feedback as ros

    class Listener(ros.LiveObservation):
        def __init__(self):
            self.arm = deque(maxlen=600)
            self.updated = threading.Condition()
            self.invalid = 0

        def receive(self, msg):
            last = self.arm[-1] if self.arm else None
            self.right_arm(msg)
            if not self.arm or self.arm[-1] is last:
                self.invalid += 1

    ros.rclpy.init(args=[])
    node = ros.rclpy.create_node(
        "fvla_force_hover_readonly", enable_rosout=False, start_parameter_services=False
    )
    listener = Listener()
    node.create_subscription(ros.ArmSlaveData, ros.ARM_TOPIC, listener.receive, ros.qos_profile_sensor_data)
    try:
        start_wall, start_mono = time.time_ns(), time.monotonic_ns()
        deadline = time.monotonic() + 6
        while time.monotonic() < deadline:
            ros.rclpy.spin_once(node, timeout_sec=0.04)
            if listener.arm and listener.arm[-1].source_ns - listener.arm[0].source_ns >= 1_000_000_000:
                break
        if (
            listener.invalid
            or not listener.arm
            or listener.arm[-1].source_ns - listener.arm[0].source_ns < 1_000_000_000
        ):
            raise ValueError("missing or invalid right arm stream")
        result = check_stream(list(listener.arm), time.time_ns(), start_wall, start_mono)
    except ValueError as exc:
        result = dict(mode="review", reason=str(exc), motion_commands=0, hardware_authorized=False)
    finally:
        node.destroy_node()
        ros.rclpy.shutdown()
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(result)
    return int(result["mode"] == "review")


if __name__ == "__main__":
    raise SystemExit(main())
