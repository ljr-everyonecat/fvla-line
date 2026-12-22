"""Bounded axial force regulation for a locally planar phantom scan.

All geometry and the compensated wrench use the same work frame. The probe's
tool +Z points into the phantom. Times are seconds on the local monotonic
clock at acquisition. Commands are Cartesian proposals for an exclusive
controller with independently validated workspace, IK and stop behavior.
"""

from dataclasses import dataclass, fields
from enum import Enum
import math

import numpy as np


class ScanPhase(str, Enum):
    APPROACH = "approach"
    SETTLE = "settle"
    SCAN = "scan"
    RETRACT = "retract"
    DONE = "done"
    STOPPED = "stopped"


@dataclass(frozen=True)
class Pose:
    position_m: tuple[float, float, float]
    quaternion_xyzw: tuple[float, float, float, float]


@dataclass(frozen=True)
class PoseSample:
    timestamp_s: float
    pose: Pose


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


@dataclass(frozen=True)
class ForceScanConfig:
    target_min_n: float
    target_max_n: float
    contact_on_n: float
    contact_off_n: float
    hard_limit_n: float
    max_force_age_s: float
    max_tick_gap_s: float
    max_approach_m: float
    max_correction_m: float
    max_retract_m: float
    max_normal_speed_m_s: float
    gain_m_s_per_n: float
    contact_confirm_s: float
    settle_s: float
    contact_loss_s: float
    approach_timeout_s: float
    settle_timeout_s: float
    retract_timeout_s: float
    max_tangential_step_m: float
    max_orientation_step_rad: float
    max_transverse_force_n: float
    max_moment_nm: float
    max_pose_age_s: float
    max_position_error_m: float
    max_command_step_m: float
    scan_timeout_s: float
    max_tangent_speed_m_s: float
    max_axis_tilt_rad: float = math.radians(5)
    max_orientation_error_rad: float = math.radians(5)
    max_tangential_travel_m: float = 0.10
    max_sample_skew_s: float = 0.02

    def __post_init__(self):
        if not all(math.isfinite(getattr(self, f.name)) and getattr(self, f.name) > 0 for f in fields(self)):
            raise ValueError("all force scan settings must be finite and positive")
        if not (
            self.contact_off_n
            < self.contact_on_n
            <= self.target_min_n
            < self.target_max_n
            < self.hard_limit_n
        ):
            raise ValueError("expected contact_off < contact_on <= target_min < target_max < hard_limit")
        if not (
            self.max_axis_tilt_rad < math.pi / 2
            and max(self.max_orientation_step_rad, self.max_orientation_error_rad) < math.pi
        ):
            raise ValueError("pose angle limits must be in radians and smaller than a half turn")


@dataclass(frozen=True)
class ScanResult:
    phase: ScanPhase
    pose: Pose | None
    compression_n: float | None
    normal_offset_m: float
    reason: str | None = None
    consume_nominal: bool = False
    correction_m: float = 0.0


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


def _angle(a, b):
    return 2 * math.acos(float(np.clip(abs(a @ b), 0, 1)))


def axial_delta(config, compression_n, dt):
    """Unsaturated travel request (m), with a bounded speed. Positive is inward."""
    if not (math.isfinite(compression_n) and 0 < dt <= config.max_tick_gap_s):
        raise ValueError("invalid feedback or interval")
    if not -config.contact_on_n < compression_n < config.hard_limit_n:
        raise ValueError("force outside correction envelope")
    error = (config.target_min_n + config.target_max_n) / 2 - compression_n
    limit = config.max_normal_speed_m_s
    return float(np.clip(error * config.gain_m_s_per_n, -limit, limit)) * dt


class ForceScanController:
    """Advance once per local control tick. A stopped instance is latched."""

    def __init__(self, config: ForceScanConfig):
        self.config = config
        self.phase = ScanPhase.DONE
        self._started = False
        self._reason = None
        self._offset = 0.0
        self._compression = None

    def start(self, approach_start: Pose, now_s: float, bias_force_n=(0, 0, 0), *, prior_stamps=(None, None)):
        if self._started or self.phase == ScanPhase.STOPPED:
            raise RuntimeError("use a new controller after completion or an inspected stop")
        if not math.isfinite(now_s):
            raise ValueError("start time must be finite")
        origin, orientation = _pose_arrays(approach_start)
        bias = _vector(bias_force_n, 3)
        self._origin, self._orientation = origin.copy(), orientation
        self._axis = _tool_axis(orientation)
        self._baseline = float(-bias @ self._axis)
        self._tangent = np.zeros(3)
        self._goal = self._tangent.copy()
        self._correction = 0.0
        self._command = origin.copy()
        self._anchor = None
        self._contact_since = None
        self._in_band_since = None
        self._lost_since = None
        self._release_since = None
        self._retract_from = None
        self._stage_start = self._last_tick = now_s
        self._last_pose_stamp, self._last_force_stamp = prior_stamps
        self.phase = ScanPhase.APPROACH
        self._started = True

    @property
    def initial_axis(self):
        return self._axis.copy()

    def _result(self, pose=None, consumed=False):
        return ScanResult(
            self.phase,
            pose,
            self._compression,
            self._offset,
            self._reason,
            consumed,
            getattr(self, "_correction", 0.0) if pose is not None else 0.0,
        )

    def stop(self, reason):
        """Latch a stop and suppress further pose commands."""
        if self.phase != ScanPhase.STOPPED:
            self.phase = ScanPhase.STOPPED
            self._reason = reason
        return self._result()

    def _enter(self, phase, now_s):
        self.phase, self._stage_start = phase, now_s

    def _checked_stamp(self, stamp, previous, now, age, label):
        if not math.isfinite(stamp) or stamp > now or now - stamp > age:
            raise ValueError(f"{label} sample is stale or future-dated")
        if previous is not None and stamp <= previous:
            raise ValueError(f"{label} timestamp repeated or moved backwards")

    def _read(self, now, measured, wrench):
        c = self.config
        self._checked_stamp(measured.timestamp_s, self._last_pose_stamp, now, c.max_pose_age_s, "pose")
        self._checked_stamp(wrench.timestamp_s, self._last_force_stamp, now, c.max_force_age_s, "force")
        if abs(measured.timestamp_s - wrench.timestamp_s) > c.max_sample_skew_s:
            raise ValueError("pose and force samples are not sufficiently aligned")
        if not wrench.valid:
            raise ValueError("invalid force sample")
        position, orientation = _pose_arrays(measured.pose)
        local_axis = _tool_axis(orientation)
        if local_axis @ self._axis < math.cos(c.max_axis_tilt_rad):
            raise ValueError("measured probe axis left the allowed patch orientation")
        if _angle(self._orientation, orientation) > c.max_orientation_error_rad:
            raise ValueError("measured orientation did not follow the last command")
        if np.linalg.norm(position - self._command) > c.max_position_error_m:
            raise ValueError("measured pose did not follow the last command")
        force = _vector(wrench.force_n, 3)
        moment = _vector(wrench.moment_nm, 3)
        measured_axial = float(force @ local_axis)
        self._compression = -measured_axial - self._baseline
        if self._compression <= -c.contact_on_n:
            raise ValueError("unexpected tensile force or wrong axis sign")
        if max(abs(measured_axial), abs(self._compression)) >= c.hard_limit_n:
            raise ValueError("axial force limit reached")
        if np.linalg.norm(force - measured_axial * local_axis) >= c.max_transverse_force_n:
            raise ValueError("transverse force limit reached")
        if np.linalg.norm(moment) >= c.max_moment_nm:
            raise ValueError("moment limit reached")
        self._last_pose_stamp, self._last_force_stamp = measured.timestamp_s, wrench.timestamp_s
        return position

    def _regulate(self, dt):
        c = self.config
        force = self._compression
        wanted = self._offset + axial_delta(c, force, dt)
        lower = self._anchor - c.max_correction_m
        upper = min(self._anchor + c.max_correction_m, c.max_approach_m)
        if not c.target_min_n <= force <= c.target_max_n and (
            (wanted < lower and self._offset <= lower) or (wanted > upper and self._offset >= upper)
        ):
            raise ValueError("normal correction travel exhausted")
        updated = float(np.clip(wanted, lower, upper))
        self._correction = updated - self._offset
        self._offset = updated

    def _take_nominal(self, nominal):
        c = self.config
        position, orientation = _pose_arrays(nominal)
        delta = position - self._origin
        tangent = delta - self._axis * (delta @ self._axis)
        if np.linalg.norm(tangent) > c.max_tangential_travel_m:
            raise ValueError("nominal path left the allowed patch radius")
        if np.linalg.norm(tangent - self._tangent) > c.max_tangential_step_m:
            raise ValueError("nominal tangential step exceeds configured limit")
        if _tool_axis(orientation) @ self._axis < math.cos(c.max_axis_tilt_rad):
            raise ValueError("nominal probe axis left the allowed patch orientation")
        if _angle(self._orientation, orientation) > c.max_orientation_step_rad:
            raise ValueError("nominal orientation step exceeds configured limit")
        self._goal, self._orientation = tangent, orientation

    def _advance(self, nominal, dt):
        if nominal is not None:
            self._take_nominal(nominal)
        delta = self._goal - self._tangent
        length = np.linalg.norm(delta)
        if length > 0:
            self._tangent += delta * min(1.0, self.config.max_tangent_speed_m_s * dt / length)
        return nominal is not None

    def step(
        self,
        now_s,
        measured: PoseSample,
        wrench: ForceSample,
        nominal=None,
        *,
        finish=False,
        stop_requested=False,
    ):
        if stop_requested:
            return self.stop("operator stop")
        if self.phase in (ScanPhase.DONE, ScanPhase.STOPPED):
            return self._result()
        self._compression = None
        self._correction = 0.0
        try:
            dt = now_s - self._last_tick
            if not math.isfinite(dt) or not 0 < dt <= self.config.max_tick_gap_s:
                raise ValueError("control tick exceeded the allowed timing")
            measured_position = self._read(now_s, measured, wrench)
            result = self._step(now_s, dt, measured_position, wrench.timestamp_s, nominal, finish)
        except (AttributeError, TypeError, ValueError) as exc:
            return self.stop(str(exc))
        self._last_tick = now_s
        return result

    def _step(self, now, dt, measured_position, force_stamp, nominal, finish):
        c = self.config
        force = self._compression
        if finish and self.phase != ScanPhase.RETRACT:
            self._enter(ScanPhase.RETRACT, now)
            self._retract_from = self._offset
        elapsed = now - self._stage_start
        consume = False

        if self.phase == ScanPhase.APPROACH:
            if elapsed > c.approach_timeout_s:
                return self.stop("approach timed out")
            if force >= c.contact_on_n:
                if self._contact_since is None:
                    self._contact_since = force_stamp
                if force_stamp - self._contact_since >= c.contact_confirm_s:
                    self._anchor = self._offset
                    self._enter(ScanPhase.SETTLE, now)
            else:
                self._contact_since = None
                if self._offset >= c.max_approach_m:
                    return self.stop("no contact within approach travel")
                self._offset = min(c.max_approach_m, self._offset + c.max_normal_speed_m_s * dt)

        elif self.phase in (ScanPhase.SETTLE, ScanPhase.SCAN):
            if self.phase == ScanPhase.SCAN and elapsed > c.scan_timeout_s:
                return self.stop("scan timed out")
            if self.phase == ScanPhase.SETTLE and elapsed > c.settle_timeout_s:
                return self.stop("force did not settle")
            if force < c.contact_off_n:
                self._in_band_since = None
                if self._lost_since is None:
                    self._lost_since = now
                if now - self._lost_since >= c.contact_loss_s:
                    return self.stop("contact lost")
            else:
                self._lost_since = None
                in_band = c.target_min_n <= force <= c.target_max_n
                self._regulate(dt)
                if self.phase == ScanPhase.SETTLE:
                    if not in_band:
                        self._in_band_since = None
                    elif self._in_band_since is None:
                        self._in_band_since = force_stamp
                    elif force_stamp - self._in_band_since >= c.settle_s:
                        self._enter(ScanPhase.SCAN, now)
                elif in_band:
                    consume = self._advance(nominal, dt)

        elif self.phase == ScanPhase.RETRACT:
            if elapsed > c.retract_timeout_s:
                return self.stop("retract did not reach confirmed clearance")
            target = self._retract_from - c.max_retract_m
            self._offset = max(target, self._offset - c.max_normal_speed_m_s * dt)
            if force < c.contact_off_n:
                if self._release_since is None:
                    self._release_since = force_stamp
            else:
                self._release_since = None
            remaining = (measured_position - self._origin) @ self._axis - target
            if (
                self._offset <= target
                and abs(remaining) <= c.max_position_error_m
                and self._release_since is not None
                and force_stamp - self._release_since >= c.contact_confirm_s
            ):
                self._enter(ScanPhase.DONE, now)

        cmd = self._origin + self._tangent + self._axis * self._offset
        if (
            np.linalg.norm(cmd - self._command) > c.max_command_step_m
            or np.linalg.norm(cmd - measured_position) > c.max_position_error_m
        ):
            return self.stop("Cartesian command exceeds the configured step or tracking limit")
        self._command = cmd
        if self.phase == ScanPhase.DONE:
            return self._result()
        pose = Pose(tuple(cmd), tuple(self._orientation))
        return self._result(pose, consume)
