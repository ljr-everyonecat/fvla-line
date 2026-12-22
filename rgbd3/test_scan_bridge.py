"""Exercise the OpenPI action-to-scan bridge with an in-memory controller."""

import unittest

from force_scan import ForceSample, Pose, PoseSample, ScanPhase, ScanResult
from force_scan_executor import PolicyScanExecutor


ORIENTATION = (0.0, 0.0, 0.0, 1.0)
STATIONARY = Pose((0.0, 0.0, 0.0), ORIENTATION)


def action_chunk(start):
    return [[float(start + step), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] for step in range(10)]


class RecordingController:
    def __init__(self, phase):
        self.phase = phase
        self.calls = []
        self.allow_nominal = True
        self.stop_reason = None

    def stop(self, reason):
        self.phase = ScanPhase.STOPPED
        self.stop_reason = reason
        return ScanResult(self.phase, None, None, 0.0, reason)

    def step(self, now_s, measured, wrench, nominal=None, *, finish=False, stop_requested=False):
        self.calls.append((nominal, finish))
        if stop_requested:
            return self.stop("operator stop")
        if self.phase == ScanPhase.STOPPED:
            return ScanResult(self.phase, None, None, 0.0, self.stop_reason)
        if finish:
            self.phase = ScanPhase.RETRACT
        consume = self.phase == ScanPhase.SCAN and self.allow_nominal and nominal is not None
        pose = nominal if consume else STATIONARY
        return ScanResult(self.phase, pose, 3.0, 0.0, consume_nominal=consume)


class BridgeChecks(unittest.TestCase):
    def build_bridge(self, *, phase=ScanPhase.SCAN, max_age=3.0, max_wait=0.3, transmit=None, stop=None):
        self.controller = RecordingController(phase)
        self.commands = []
        self.fk_inputs = []
        self.stop_calls = []

        def fk(joints):
            self.fk_inputs.append(tuple(joints))
            return Pose((float(joints[0]), 0.0, 0.0), ORIENTATION)

        self.bridge = PolicyScanExecutor(
            self.controller,
            fk,
            transmit if transmit is not None else lambda command: self.commands.append(command) is None,
            stop if stop is not None else lambda: self.stop_calls.append("stop") is None,
            waypoint_period_s=0.05,
            max_policy_age_s=max_age,
            max_policy_wait_s=max_wait,
        )

    def tick(self, now, **kwargs):
        measured = PoseSample(now, STATIONARY)
        wrench = ForceSample(now, (0.0, 0.0, -3.0), (0.0, 0.0, 0.0))
        return self.bridge.tick(now, measured, wrench, **kwargs)

    def assert_rejected(self, actions, observation, now):
        try:
            accepted = self.bridge.submit_actions(actions, observation, now)
        except ValueError:
            return
        self.assertIs(accepted, False)

    def test_blocked_force_does_not_consume_a_waypoint(self):
        self.build_bridge(phase=ScanPhase.APPROACH)
        self.assertTrue(self.bridge.submit_actions(action_chunk(1), 1.0, 1.0))
        self.assertEqual(len(self.fk_inputs), 10)
        self.assertEqual(self.tick(1.05).phase, ScanPhase.APPROACH)
        self.controller.phase = ScanPhase.SCAN
        self.controller.allow_nominal = False
        self.assertFalse(self.tick(1.11).consume_nominal)
        self.assertFalse(self.tick(1.17).consume_nominal)
        self.controller.allow_nominal = True
        result = self.tick(1.23)
        self.assertTrue(result.consume_nominal)
        self.assertEqual(result.pose.position_m[0], 1.0)
        self.assertFalse(self.tick(1.24).consume_nominal)
        result = self.tick(1.30)
        self.assertTrue(result.consume_nominal)
        self.assertEqual(result.pose.position_m[0], 2.0)

    def test_rejects_invalid_stale_future_and_duplicate_chunks(self):
        self.build_bridge(max_age=0.5)
        self.assertTrue(self.bridge.submit_actions(action_chunk(11), 1.0, 1.05))
        invalid = action_chunk(1)
        invalid[-1][-1] = float("nan")
        for chunk, observed, now in (
            (invalid, 1.06, 1.07),
            (action_chunk(1)[:-1], 1.07, 1.08),
            (action_chunk(1), 0.9, 1.09),
            (action_chunk(1), 1.0, 1.10),
            (action_chunk(1), 0.5, 1.11),
            (action_chunk(1), 1.20, 1.12),
        ):
            with self.subTest(observation=observed, now=now):
                self.assert_rejected(chunk, observed, now)
        self.assertEqual(self.tick(1.17).pose.position_m[0], 11.0)

    def test_expired_chunk_waits_for_fresh_input(self):
        self.build_bridge(max_age=0.15)
        self.assertTrue(self.bridge.submit_actions(action_chunk(1), 1.0, 1.0))
        self.assertTrue(self.tick(1.05).consume_nominal)
        idle = self.tick(1.18)
        self.assertEqual(idle.phase, ScanPhase.SCAN)
        self.assertFalse(idle.consume_nominal)
        self.assertEqual(self.controller.calls[-1], (None, False))
        self.assertTrue(self.bridge.submit_actions(action_chunk(20), 1.18, 1.18))
        self.assertEqual(self.tick(1.25).pose.position_m[0], 20.0)

    def test_empty_chunk_waits_then_stops_without_retracting(self):
        self.build_bridge()
        self.assertTrue(self.bridge.submit_actions(action_chunk(5), 1.0, 1.0))
        for i in range(10):
            result = self.tick(1.06 + 0.06 * i)
            self.assertTrue(result.consume_nominal)
            self.assertEqual(result.pose.position_m[0], 5.0 + i)
        waiting = self.tick(1.65)
        self.assertEqual(waiting.phase, ScanPhase.SCAN)
        self.assertEqual(self.controller.calls[-1], (None, False))
        stopped = self.tick(2.0)
        self.assertEqual(stopped.phase, ScanPhase.STOPPED)
        self.tick(2.05)
        self.assertEqual(self.stop_calls, ["stop"])
        self.assertTrue(all(not finish for _, finish in self.controller.calls))

    def test_explicit_finish_does_not_consume_pending_waypoint(self):
        self.build_bridge()
        self.assertTrue(self.bridge.submit_actions(action_chunk(5), 1.0, 1.0))
        result = self.tick(1.07, finish=True)
        self.assertEqual(result.phase, ScanPhase.RETRACT)
        self.assertFalse(result.consume_nominal)
        self.assertEqual(self.controller.calls[-1], (None, True))

    def test_command_failure_stops_once_and_blocks_further_commands(self):
        command_attempts = []

        def unavailable(pose):
            command_attempts.append(pose)
            raise OSError("command transport failed")

        self.build_bridge(transmit=unavailable)
        self.assertTrue(self.bridge.submit_actions(action_chunk(7), 1.0, 1.0))
        stopped = self.tick(1.07)
        self.assertEqual(stopped.phase, ScanPhase.STOPPED)
        self.assertIsNone(stopped.pose)
        self.assertEqual(self.tick(1.13).phase, ScanPhase.STOPPED)
        self.assertEqual(len(command_attempts), 1)
        self.assertEqual(self.stop_calls, ["stop"])

    def test_operator_stop_prevents_send_and_latches(self):
        self.build_bridge()
        self.assertTrue(self.bridge.submit_actions(action_chunk(5), 1.0, 1.0))
        stopped = self.tick(1.06, stop_requested=True)
        self.assertEqual(stopped.phase, ScanPhase.STOPPED)
        self.assertIsNone(stopped.pose)
        self.tick(1.12)
        self.assertEqual(self.commands, [])
        self.assertEqual(self.stop_calls, ["stop"])

    def test_stop_transport_errors_retry_until_acknowledged(self):
        attempts = []
        outcomes = iter((False, OSError("stop transport is unavailable"), True))

        def stop():
            attempts.append("stop")
            outcome = next(outcomes)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        self.build_bridge(stop=stop)
        with self.assertRaisesRegex(RuntimeError, "did not acknowledge stop"):
            self.tick(1.06, stop_requested=True)
        self.assertEqual(self.controller.phase, ScanPhase.STOPPED)
        with self.assertRaisesRegex(OSError, "stop transport is unavailable"):
            self.tick(1.12)
        self.assertEqual(self.tick(1.18).phase, ScanPhase.STOPPED)
        self.assertEqual(self.tick(1.24).phase, ScanPhase.STOPPED)
        self.assertEqual(attempts, ["stop"] * 3)
        self.assertEqual(self.commands, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
