"""Decode RealBot01 feedback and targets without the press dataset scripts."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from mcap.reader import make_reader as make_reader
from mcap_ros2.decoder import DecoderFactory as DecoderFactory
import cv2
import numpy as np

from convert_mcap import (
    CameraStream as CameraStream,
    check_mcap_boundaries as check_mcap_boundaries,
    stamp_ns,
    xyz,
)
from force_scan import ForceSample, Pose, _pose_arrays, _tool_axis
import openpi_fvla as fvla

ARM_TOPIC = "/mcap/slave_arm_right"


TARGET_TOPIC = "/robot_master/cmd"


@dataclass(frozen=True)
class ArmObservation:
    log_ns: int
    source_ns: int
    wrench_ns: int
    joints: np.ndarray
    force: np.ndarray
    position: np.ndarray
    compression_n: float


@dataclass
class CameraBuffer:
    source_ns: list
    log_ns: list
    payloads: list


@dataclass
class Recording:
    source: Path
    origin_ns: int
    arm: list
    goal_log_ns: np.ndarray
    goals: np.ndarray
    chest: CameraBuffer
    streams: dict


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_target(message, raw_log_ns, goal_times, goals):
    values = json.loads(message.data).get("arm_right", {}).get("position")
    if (
        not isinstance(values, list)
        or len(values) != fvla.JOINT_DIM
        or any(isinstance(value, bool) or not np.isfinite(value) for value in values)
    ):
        raise ValueError("A target packet lacks a valid right-arm seven-joint target")
    goal_times.append(raw_log_ns)
    goals.append(np.asarray(values, dtype=np.float64) * np.pi / 180000)


def parse_arm(message, raw_log_ns):
    names = message.joint_state.name
    joints = dict(zip(names, message.joint_state.position, strict=True))
    expected = tuple(f"joint{i}" for i in range(1, fvla.JOINT_DIM + 1))
    if len(names) != fvla.JOINT_DIM or set(names) != set(expected):
        raise ValueError("Cannot identify the seven right-arm joints")
    joint_values = np.asarray([joints[name] for name in expected], dtype=np.float64)
    wrench = message.wrench_stamped
    if wrench.header.frame_id != "right":
        raise ValueError("Unexpected right-arm wrench frame")
    source_ns, wrench_ns = stamp_ns(message.header), stamp_ns(wrench.header)
    position, rotation = _pose_arrays(
        Pose(tuple(xyz(message.pose.position)), (*xyz(message.pose.orientation), message.pose.orientation.w))
    )
    force = ForceSample.from_realbot_work_values(0, xyz(wrench.wrench.force) + xyz(wrench.wrench.torque))
    compression = float(-np.dot(force.force_n, _tool_axis(rotation)))
    if not np.isfinite(joint_values).all() or not np.isfinite(compression):
        raise ValueError("Right-arm feedback contains a non-finite value")
    return ArmObservation(
        raw_log_ns,
        source_ns,
        wrench_ns,
        joint_values,
        np.asarray([*force.force_n, *force.moment_nm], dtype=np.float64),
        position,
        compression,
    )


def letterbox_rgb(bgr):
    height, width = bgr.shape[:2]
    factor = fvla.IMAGE_SIZE / max(height, width)
    width, height = round(width * factor), round(height * factor)
    rgb = cv2.cvtColor(cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    output = np.zeros((fvla.IMAGE_SIZE, fvla.IMAGE_SIZE, 3), dtype=np.uint8)
    x, y = (fvla.IMAGE_SIZE - width) // 2, (fvla.IMAGE_SIZE - height) // 2
    output[y : y + height, x : x + width] = rgb
    return output
