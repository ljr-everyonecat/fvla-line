"""Robot-side optional ROS snapshot for offline prediction. No command publisher or control socket."""

import argparse
import threading
import time
from collections import deque
from pathlib import Path
import numpy as np
from rgbd import AGE_MS, KEY, RGB, decode_depth, require, SCHEMA, LIVE_TOPICS


def pair(arm, frames, previous, now_ns):
    for a in reversed(arm):
        if not 0 <= now_ns - a.source_ns <= 50_000_000:
            continue
        chosen = {}
        for key, budget in zip((*RGB, KEY), AGE_MS, strict=True):
            match = next(
                (
                    f
                    for f in reversed(frames[key])
                    if previous[key] < f[0] <= a.source_ns and f[1] <= a.arrival_ns
                ),
                None,
            )
            if match is None or a.source_ns - match[0] > budget * 1_000_000:
                break
            chosen[key] = match
        if len(chosen) == len(LIVE_TOPICS):
            return a, chosen
    return None


def single_observation(items, prompt, rgb_decode):
    require(bool(prompt.strip()) and len(items) > 0, "missing prompt/context")
    a, frames = items[-1]
    require(set(frames) == set(LIVE_TOPICS), "incorrect views")
    q = np.asarray(a.state_rad, np.float32)
    f = np.asarray(a.wrench_si, np.float32)
    require(
        q.shape == (7,) and f.shape == (6,) and np.isfinite(q).all() and np.isfinite(f).all(), "invalid state"
    )
    d, ratio = decode_depth(*frames[KEY][2:])
    result = dict(
        prompt=prompt,
        schema=SCHEMA,
        arm_stamp_ns=a.source_ns,
        arm_arrival_ns=a.arrival_ns,
        depth_valid_ratio=ratio,
        **{
            KEY: d,
            "observation.state": q,
            "observation.force": f,
            "observation.force_valid": np.array([True]),
        },
    )
    for k in RGB:
        result[k] = rgb_decode(frames[k][3])
    for k, frame in frames.items():
        result[k + "_stamp_ns"] = frame[0]
        result[k + "_arrival_ns"] = frame[1]
    return result


def capture():
    import ros_feedback as ros

    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--prompt", required=True)
    opt = ap.parse_args()

    class Source(ros.LiveObservation):
        def __init__(self, node):
            # Reuse the validated right-arm callback without subscribing to old cameras.
            self.frames = {k: deque(maxlen=24) for k in LIVE_TOPICS}
            self.arm = deque(maxlen=240)
            self.previous_stamps = dict.fromkeys(LIVE_TOPICS, 0)
            self.updated = threading.Condition()
            self.subscriptions = [
                node.create_subscription(
                    ros.CompressedImage,
                    topic,
                    lambda msg, k=k: self.camera(msg, k),
                    ros.qos_profile_sensor_data,
                )
                for k, topic in LIVE_TOPICS.items()
            ]
            self.subscriptions.append(
                node.create_subscription(
                    ros.ArmSlaveData, ros.ARM_TOPIC, self.right_arm, ros.qos_profile_sensor_data
                )
            )

        def camera(self, msg, name):
            frame = (ros.stamp_ns(msg.header), time.time_ns(), msg.format, bytes(msg.data))
            with self.updated:
                buf = self.frames[name]
                if frame[0] <= 0 or (buf and frame[0] <= buf[-1][0]):
                    return
                buf.append(frame)
                self.updated.notify_all()

        def read(self, timeout):
            with self.updated:
                row = self.updated.wait_for(
                    lambda: pair(self.arm, self.frames, self.previous_stamps, time.time_ns()), timeout
                )
                require(row is not None, "no fresh chest RGB, depth and right wrist match")
                self.previous_stamps = {k: v[0] for k, v in row[1].items()}
                return row

    ros.rclpy.init()
    node = ros.rclpy.create_node("fvla_rgbd_snapshot_readonly")
    src = Source(node)
    ex = ros.SingleThreadedExecutor()
    ex.add_node(node)
    worker = threading.Thread(target=ex.spin, daemon=True)
    worker.start()
    try:
        src.read(9)
        obs = single_observation([src.read(2)], opt.prompt, ros.to_model_rgb)
        with opt.out.open("xb") as out:
            np.savez_compressed(out, **obs)
        print("Saved observation only", opt.out)
    finally:
        ex.shutdown(timeout_sec=3)
        worker.join(3)
        node.destroy_node()
        ros.rclpy.shutdown()


if __name__ == "__main__":
    capture()
