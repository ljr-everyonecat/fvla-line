"""Connect a π0.5 joint-action chunk to a locally clocked force scan.

Call submit_actions from the inference side after converting its observation
timestamp to the robot clock. Call tick from one local execution thread.
The transport owns hardware workspace checks, motion watchdog and stop.
Motion callbacks report success by returning exactly True. The stop callback
must be idempotent because an unacknowledged stop is retried on the next tick.
"""

import math
from threading import Lock

import numpy as np

from force_scan import Pose, ScanPhase, _pose_arrays
from openpi_fvla import ACTION_HORIZON, JOINT_DIM


class PolicyScanExecutor:
    def __init__(
        self,
        controller,
        forward_kinematics,
        send_pose,
        stop_motion,
        *,
        waypoint_period_s,
        max_policy_age_s,
        max_policy_wait_s,
        require_stream=False,
    ):
        timing = (waypoint_period_s, max_policy_age_s, max_policy_wait_s)
        if not all(math.isfinite(value) and value > 0 for value in timing):
            raise ValueError("executor time settings must be finite and positive")
        self.controller = controller
        self._require_stream = require_stream
        self.waypoint_period_s, self.max_policy_age_s, self.max_policy_wait_s = timing
        self._fk = forward_kinematics
        self._send_pose = send_pose
        self._stop_motion = stop_motion
        self._lock = Lock()
        self._poses = ()
        self._observation_s = None
        self._cursor = 0
        self._next_waypoint_s = -math.inf
        self._waiting_since = None
        self._stop_acknowledged = False
        self._closed = False

    @property
    def stop_acknowledged(self):
        return self._stop_acknowledged

    def submit_actions(self, actions, observation_time_s, now_s, *, valid_steps=ACTION_HORIZON):
        """Accept one fresh `policy.infer(...)["actions"]` array, shaped (10, 7)."""
        if not (
            math.isfinite(now_s)
            and math.isfinite(observation_time_s)
            and 0 <= now_s - observation_time_s <= self.max_policy_age_s
        ):
            raise ValueError("policy observation is stale or future-dated")
        targets = np.asarray(actions)
        if (
            targets.shape != (ACTION_HORIZON, JOINT_DIM)
            or targets.dtype.kind not in "fiu"
            or not np.isfinite(targets).all()
        ):
            raise ValueError("policy actions must be finite (10, 7) absolute joint targets in radians")
        if type(valid_steps) is not int or not 1 <= valid_steps <= ACTION_HORIZON:
            raise ValueError("invalid action window length")
        poses = []
        for joints in targets:
            pose = self._fk(tuple(float(value) for value in joints))
            position, quaternion = _pose_arrays(pose)
            poses.append(Pose(tuple(position), tuple(quaternion)))

        with self._lock:
            if self._closed:
                raise ValueError("scan is ending or has stopped")
            if self._observation_s is not None and observation_time_s <= self._observation_s:
                raise ValueError("policy observations must arrive in strictly increasing order")
            self._poses = tuple(poses[:valid_steps])
            self._cursor = 0
            self._observation_s = observation_time_s
        return True

    def _tick(self, now_s, pose, wrench, finish, stop_requested):
        with self._lock:
            if finish or stop_requested:
                self._closed = True
            nominal = None
            if (
                self._require_stream
                and not self._closed
                and (
                    self._observation_s is None
                    or not 0 <= now_s - self._observation_s <= self.max_policy_age_s
                )
            ):
                self._closed = True
                return self.controller.stop("no fresh policy waypoints")
            if self.controller.phase == ScanPhase.SCAN and not self._closed:
                fresh = (
                    self._cursor < len(self._poses) or now_s < self._next_waypoint_s
                ) and 0 <= now_s - self._observation_s <= self.max_policy_age_s
                if fresh:
                    self._waiting_since = None
                    if now_s >= self._next_waypoint_s:
                        nominal = self._poses[self._cursor]
                else:
                    if self._waiting_since is None:
                        self._waiting_since = now_s
                        if self._poses and self._cursor == len(self._poses):
                            self._waiting_since = min(now_s, self._next_waypoint_s)
                    if now_s - self._waiting_since >= self.max_policy_wait_s:
                        self._closed = True
                        return self.controller.stop("no fresh policy waypoints")
            result = self.controller.step(
                now_s, pose, wrench, nominal, finish=finish, stop_requested=stop_requested
            )
            if result.consume_nominal:
                self._cursor += 1
                self._next_waypoint_s = now_s + self.waypoint_period_s
            if result.phase in (ScanPhase.DONE, ScanPhase.STOPPED):
                self._closed = True
            return result

    def tick(self, now_s, measured, wrench, *, finish=False, stop_requested=False):
        """Issue at most one Cartesian pose. Stop callback errors propagate."""
        try:
            result = self._tick(now_s, measured, wrench, finish, stop_requested)
            if result.pose is not None and result.phase not in (ScanPhase.STOPPED, ScanPhase.DONE):
                accepted = self._send_pose(result.pose)
                if accepted is not True:
                    raise RuntimeError("transport rejected the pose")
        except Exception as exc:
            with self._lock:
                self._closed = True
            result = self.controller.stop(f"execution failed: {exc}")
        if result.phase in (ScanPhase.STOPPED, ScanPhase.DONE) and not self._stop_acknowledged:
            stopped = self._stop_motion()
            if stopped is not True:
                raise RuntimeError("transport did not acknowledge stop")
            self._stop_acknowledged = True
        return result
