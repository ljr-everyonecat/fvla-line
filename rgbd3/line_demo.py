"""Closed-only execution boundary for a fixed local patch. No device transport.

One local thread owns feedback and tick(). Inference runs separately. Device
implementers must validate the full trajectory, frames and stops independently.
"""

import math
import time
from threading import Event
from pathlib import Path
import csv

import numpy as np

from force_scan import ForceSample, PoseSample, ScanPhase, ForceScanController, _pose_arrays, _tool_axis
from force_scan_executor import PolicyScanExecutor


def baseline(frames, now, cfg):
    """Chronological unloaded (PoseSample, ForceSample) pairs, same local clock."""
    if len(frames) < 2:
        raise ValueError("need a stationary unloaded baseline")
    pose = frames[-1][0].pose
    origin, q = _pose_arrays(pose)
    axis = _tool_axis(q)
    readings = []
    previous = None
    for state, wrench in frames:
        pos, rotation = _pose_arrays(state.pose)
        data = np.asarray((*wrench.force_n, *wrench.moment_nm), float)
        stamps = np.array([state.timestamp_s, wrench.timestamp_s])
        if (
            not wrench.valid
            or data.shape != (6,)
            or not np.isfinite(data).all()
            or not np.isfinite(stamps).all()
            or not np.isfinite(now)
            or np.max(stamps) > now
            or abs(stamps[1] - stamps[0]) > cfg.max_sample_skew_s
        ):
            raise ValueError("invalid baseline frame")
        if previous is not None and not np.all(
            (stamps > previous) & (stamps - previous <= cfg.max_tick_gap_s)
        ):
            raise ValueError("baseline clock or gap")
        previous = stamps
        if (
            np.linalg.norm(pos - origin) > 0.002
            or _tool_axis(rotation) @ axis < math.cos(cfg.max_axis_tilt_rad)
            or np.linalg.norm(data[:3]) >= cfg.contact_on_n
            or np.linalg.norm(data[3:]) >= cfg.max_moment_nm
        ):
            raise ValueError("check hover motion, residual load and calibration")
        readings.append(-float(data[:3] @ _tool_axis(rotation)))
    if (
        previous[1] - frames[0][1].timestamp_s < 0.5
        or now - previous[1] > cfg.max_force_age_s
        or now - previous[0] > cfg.max_pose_age_s
        or np.ptp(readings) > 0.5
    ):
        raise ValueError("short, stale or unstable baseline")
    return pose, -np.median(readings) * axis


def feedback(sample, to_monotonic):
    """ROS ArmFeedback in SI/mm. Caller maps both acquisition stamps to local monotonic time."""
    from force_scan import Pose

    pose_time_s = to_monotonic(sample.source_ns)
    force_time_s = to_monotonic(sample.wrench_ns)
    return (
        PoseSample(pose_time_s, Pose(tuple(np.array(sample.tcp_mm) * 0.001), sample.quaternion_xyzw)),
        ForceSample(force_time_s, sample.force_n, sample.moment_nm),
    )


class LineDemo:
    """Accept only corrected pose proposals. No uncorrected action fallback."""

    def __init__(self, cfg, hover, now, fk, checked_send, stop, *, max_policy_age_s):
        if (cfg.target_min_n, cfg.target_max_n) != (3.0, 8.0):
            raise ValueError("expected 3–8 N")
        pose, bias = baseline(hover, now, cfg)
        self.controller = ForceScanController(cfg)
        self.controller.start(
            pose, now, bias, prior_stamps=(hover[-1][0].timestamp_s, hover[-1][1].timestamp_s)
        )
        self._executor = PolicyScanExecutor(
            self.controller,
            fk,
            checked_send,
            stop,
            waypoint_period_s=0.1,
            max_policy_age_s=max_policy_age_s,
            max_policy_wait_s=cfg.max_tick_gap_s,
            require_stream=True,
        )
        self._cancel = Event()
        self._finalized = False
        self.trace = []
        self.predictions = 0

    def submit_prediction(self, actions, observation_s, now_s, *, valid_steps=10):
        try:
            return self._executor.submit_actions(actions, observation_s, now_s, valid_steps=valid_steps)
        except Exception:
            self._cancel.set()
            raise

    def infer(self, policy, observation, observation_s, clock=time.monotonic, *, valid_steps=10):
        """Run off the servo thread with evaluate_depth.ReadOnlyPolicy and a validated aligned observation."""
        try:
            if (
                "actions" in observation
                or np.asarray(observation["observation.force_valid"]).item() is not True
            ):
                raise ValueError("labels or missing force in observation")
            actions = policy.predict(observation)
            self.submit_prediction(actions, observation_s, clock(), valid_steps=valid_steps)
            self.predictions += 1
            return True
        except Exception:
            self._cancel.set()
            raise

    def tick(self, now, measured, wrench, *, finish=False, stop_requested=False):
        before = self.controller.phase
        if finish and before not in (ScanPhase.SCAN, ScanPhase.RETRACT, ScanPhase.DONE):
            stop_requested = True
        result = self._executor.tick(
            now, measured, wrench, finish=finish, stop_requested=stop_requested or self._cancel.is_set()
        )
        if self._finalized:
            return result
        self._finalized = result.phase in (ScanPhase.STOPPED, ScanPhase.DONE)
        self.trace.append(
            dict(
                t=now,
                measured_xyz_m=getattr(getattr(measured, "pose", None), "position_m", None),
                requested_xyz_m=result.pose.position_m if result.pose else None,
                phase=before.value,
                after=result.phase.value,
                force_t=getattr(wrench, "timestamp_s", None),
                pressure_n=result.compression_n,
                delta_mm=result.correction_m * 1000,
                offset_mm=result.normal_offset_m * 1000,
                accepted=result.pose is not None,
                waypoint=result.consume_nominal,
                reason=result.reason,
            )
        )
        return result

    def save_trace(self, path):
        """Only after stopping. Keep file I/O out of the servo thread."""
        if not self.trace or self.controller.phase not in (ScanPhase.STOPPED, ScanPhase.DONE):
            raise RuntimeError("trace not final")
        with Path(path).open("x", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(self.trace[0]))
            writer.writeheader()
            writer.writerows(self.trace)

    def summary(self):
        """Accepted feedback corrections are required for a successful demonstration."""
        rows = [r for r in self.trace if r["phase"] == "scan" and r["after"] == "scan" and r["accepted"]]
        corrections = [r["delta_mm"] for r in rows if abs(r["delta_mm"]) > 1e-8]
        consumed = sum(r["waypoint"] for r in rows)
        times = [
            (b["t"] - a["t"], a["pressure_n"])
            for a, b in zip(self.trace, self.trace[1:])
            if a["phase"] == "scan" and a["after"] == "scan" and a["accepted"]
        ]
        duration = sum(dt for dt, _ in times)
        fraction = sum(dt for dt, f in times if 3 <= f <= 8) / duration if duration else 0
        # A transport acknowledgment alone is not evidence of movement.
        axis = self.controller.initial_axis
        actual = np.array([np.dot(r["measured_xyz_m"], axis) for r in rows]) * 1000
        requested = np.array([np.dot(r["requested_xyz_m"], axis) for r in rows]) * 1000
        motion = float(np.ptp(actual)) if rows else 0.0
        tracking = float(np.max(np.abs(requested - actual))) if rows else None
        return dict(
            measured_axial_range_mm=motion,
            peak_tracking_error_mm=tracking,
            completed=self.controller.phase == ScanPhase.DONE and self._executor.stop_acknowledged,
            scan_s=duration,
            pressure_pct=100 * fraction,
            pressure_pass=fraction >= 0.8,
            corrected_steps=len(corrections),
            inward=sum(x > 0 for x in corrections),
            outward=sum(x < 0 for x in corrections),
            waypoints=consumed,
            predictions=self.predictions,
            active=bool(consumed and corrections and motion > 1e-6),
            reason=self.trace[-1]["reason"] if self.trace else None,
        )

    def check_completion(self, measured_end_ok):
        """Software participation gate. Caller must independently verify the measured path and clearance."""
        report = self.summary()
        if not (
            report["completed"]
            and report["active"]
            and report["pressure_pass"]
            and report["predictions"] > 0
            and not self._cancel.is_set()
            and measured_end_ok is True
        ):
            raise RuntimeError("no evidence for completed force-regulated policy sweep")
        return report
