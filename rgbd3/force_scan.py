"""Right-arm work-frame wrench and tool axis, in SI units."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Pose:
    position_m: tuple[float, float, float]
    quaternion_xyzw: tuple[float, float, float, float]


@dataclass(frozen=True)
class ForceSample:
    timestamp_s: float
    force_n: tuple[float, float, float]
    moment_nm: tuple[float, float, float]
    valid: bool = True

    @classmethod
    def from_realbot_work_values(cls, timestamp_s, values, *, valid=True):
        """Convert the verified RealBot work-frame message scale to SI."""
        force_and_moment = _vector(values, 6) / 1000.0
        return cls(timestamp_s, tuple(force_and_moment[:3]), tuple(force_and_moment[3:]), valid)


def _vector(value, size):
    array = np.asarray(value, dtype=float)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"expected {size} finite values")
    return array


def _pose_arrays(pose):
    position = _vector(pose.position_m, 3)
    quat = _vector(pose.quaternion_xyzw, 4)
    magnitude = np.linalg.norm(quat)
    if not 0.99 <= magnitude <= 1.01:
        raise ValueError("pose quaternion must be unit length")
    return position, quat / magnitude


def _tool_axis(quat):
    x, y, z, w = quat
    return np.array([2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)])
