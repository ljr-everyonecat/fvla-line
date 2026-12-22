"""Contract, fault injection and paired 100 mm bench tests; no I/O to a robot."""

import math
from dataclasses import replace
import unittest
import numpy as np
from force_lab import bench_config, packet, mock_fk, SCENES, Scene, simulate
from force_scan import ScanPhase, Pose, PoseSample, ForceSample, axial_delta
from line_demo import LineDemo, baseline


class ForceLoopTests(unittest.TestCase):
    def setUp(self):
        self.cfg = bench_config()
        self.hover = [packet(i * 0.005, 0, 0, 0.1) for i in range(-150, 1)]
        self.sent = []
        self.stops = []
        self.demo = LineDemo(
            self.cfg,
            self.hover,
            0,
            mock_fk,
            lambda p: self.sent.append(p) is None,
            lambda: self.stops.append(1) is None,
            max_policy_age_s=0.18,
        )
        self.actions = np.zeros((10, 7))
        self.obs = {"observation.force_valid": np.array([True])}

    def test_response_sign_rate_center(self):
        self.assertGreater(axial_delta(self.cfg, 2.5, 0.005), 0)
        self.assertEqual(axial_delta(self.cfg, 5.5, 0.005), 0)
        self.assertLess(axial_delta(self.cfg, 8.5, 0.005), 0)
        self.assertLessEqual(abs(axial_delta(self.cfg, 9, 0.005)), 0.005 * self.cfg.max_normal_speed_m_s)
        for v in (math.nan, math.inf, 10.0, -2):
            with self.assertRaises(ValueError):
                axial_delta(self.cfg, v, 0.005)

    def test_baseline_veto(self):
        for bad in (
            self.hover[-50:],
            self.hover + self.hover[-1:],
            self.hover[:-1] + [packet(0, 0, 0, 2)],
            self.hover[:-1] + [packet(0, 0, 3, 0)],
        ):
            with self.assertRaises(ValueError):
                baseline(bad, 0, self.cfg)

    def test_rotated_axis_and_bias(self):
        q = (0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5))

        def pair(t, f):
            return PoseSample(t, Pose((0.0, 0.0, 0.0), q)), ForceSample(t, (-f, 0.0, 0.0), (0.0, 0.0, 0.0))

        demo = LineDemo(
            self.cfg,
            [pair(i * 0.005, 0.2) for i in range(-150, 1)],
            0,
            mock_fk,
            lambda p: True,
            lambda: True,
            max_policy_age_s=0.18,
        )
        demo.submit_prediction(self.actions, 0, 0)
        r = demo.tick(0.005, *pair(0.005, 3.7))
        self.assertAlmostEqual(r.compression_n, 3.5)

    def test_stream_required_before_approach(self):
        r = self.demo.tick(0.005, *packet(0.005, 0, 0, 0))
        self.assertEqual(r.phase, ScanPhase.STOPPED)
        self.assertEqual(self.sent, [])
        with self.assertRaises(RuntimeError):
            self.demo.check_completion(True)

    def test_bad_inference_cancels_previously_valid_path(self):
        self.demo.submit_prediction(self.actions, 0, 0)
        with self.assertRaises(ValueError):
            self.demo.infer(None, dict(self.obs, actions=self.actions), 0)
        self.demo.tick(0.005, *packet(0.005, 0, 0, 0))
        self.assertEqual(self.sent, [])
        self.assertEqual(self.stops, [1])

    def test_stale_and_duplicate_force_latch(self):
        self.demo.submit_prediction(self.actions, 0, 0)
        self.demo.tick(0.005, *packet(0.005, 0, 0, 0.1))
        s, f = packet(0.010, 0, 0, 0.1)
        r = self.demo.tick(0.010, s, replace(f, timestamp_s=0.005))
        self.assertEqual(r.phase, ScanPhase.STOPPED)
        self.demo.tick(0.015, *packet(0.015, 0, 0, 0))
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(self.stops, [1])

    def test_off_axis_torque_and_tracking(self):
        for kind in ("force", "moment", "invalid", "tracking"):
            demo = LineDemo(
                self.cfg, self.hover, 0, mock_fk, lambda p: False, lambda: True, max_policy_age_s=0.18
            )
            demo.submit_prediction(self.actions, 0, 0)
            s, f = packet(0.005, 9 if kind == "tracking" else 0, 0, 0)
            if kind == "force":
                f = replace(f, force_n=(4, 0, 0))
            if kind == "moment":
                f = replace(f, moment_nm=(0, 2, 0))
            if kind == "invalid":
                f = replace(f, valid=False)
            r = demo.tick(0.005, s, f)
            self.assertEqual(r.phase, ScanPhase.STOPPED)
            self.assertNotIn("transport", r.reason)

    def test_complete_scans_and_counterfactual(self):
        for scene in SCENES:
            with self.subTest(scene=scene):
                result, rows, trace = simulate(scene)
                self.assertTrue(result["passed"], result)
                self.assertTrue(result["inward"] and result["outward"])
                self.assertGreater(len(rows), 1900)
                self.assertEqual(trace[-1]["after"], "done")
                self.assertTrue(result["released"])
                if scene.amplitude_mm:
                    self.assertGreater(
                        result["closed_loop"]["in_band_pct"], result["open_loop"]["in_band_pct"]
                    )
                for prev, row in zip(trace, trace[1:]):
                    if row["phase"] == "scan" and row["after"] == "scan":
                        dz = (row["requested_xyz_m"][2] - prev["requested_xyz_m"][2]) * 1000
                        self.assertAlmostEqual(dz, row["delta_mm"])
                        self.assertGreaterEqual(dz * (5.5 - row["pressure_n"]), -1e-10)

    def test_failures_do_not_count_as_success(self):
        for fault, reason in [
            ("overload", "axial"),
            ("policy", "policy"),
            ("lost", "contact lost"),
            ("stale", "stale"),
            ("steep", "tangential"),
        ]:
            scene = Scene("steep", 7, 1, 3) if fault == "steep" else SCENES[0]
            r, _, trace = simulate(scene, fault=fault)
            self.assertIn(reason, r["reason"])
            self.assertTrue(r["stopped_ack"])
            self.assertFalse(r["passed"] or trace[-1]["accepted"])


class DiagnosticTests(unittest.TestCase):
    def test_preflight_clock_and_units(self):
        from types import SimpleNamespace
        from force_preflight import summarize

        frames = [
            SimpleNamespace(
                source_ns=i * 5_000_000,
                wrench_ns=i * 5_000_000 - 1_000_000,
                arrival_ns=i * 5_000_000 + 1_000_000,
                tcp_mm=(120.0, -350.0, 290.0),
                quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
                force_n=(0.0, 0.0, -0.3),
                moment_nm=(0.0, 0.0, 0.0),
            )
            for i in range(100, 301)
        ]
        result = summarize(frames, 1_502_000_000)
        self.assertFalse(result["hardware_authorized"])
        self.assertAlmostEqual(result["tcp_m"][0], 0.12)
        self.assertAlmostEqual(result["max_header_age_ms"], 2.0)
        frames[-1].wrench_ns -= 30_000_000
        with self.assertRaises(ValueError):
            summarize(frames, 1_502_000_000)

    def test_same_prediction_shadow_diagnostic(self):
        from force_lab import SyntheticPolicy
        from policy_shadow import compare

        path = np.zeros((10, 7))
        path[0, :2] = (0.001, 0.0004)
        obs = {
            "observation.state": np.zeros(7),
            "observation.force_valid": np.array([True]),
            "observation.force": np.array([0.0, 0.0, -8.5, 0.0, 0.0, 0.0]),
        }
        r = compare(SyntheticPolicy(path), obs, mock_fk, 0.0, bench_config())
        self.assertTrue(r["opposite"])
        self.assertAlmostEqual(r["raw_first_axial_mm"], 0.4)
        self.assertAlmostEqual(r["tangent_mm"], 1.0)
        with self.assertRaises(ValueError):
            compare(SyntheticPolicy(path), dict(obs, actions=path), mock_fk, 0.0, bench_config())

    def test_outside_band_holds_scan_and_regulates(self):
        from force_scan import ForceScanController
        from force_lab import pose

        for pressure, sign in [(2.0, 1), (8.5, -1)]:
            ctrl = ForceScanController(bench_config())
            ctrl.start(pose(0, 0), 0)
            origin = pose(0, 0)
            for n in range(1, 251):
                t = n * 0.005
                _, w = packet(t, 0, 0, 5.5)
                result = ctrl.step(t, PoseSample(t, origin), w)
                origin = result.pose
                if result.phase == ScanPhase.SCAN:
                    break
            self.assertEqual(result.phase, ScanPhase.SCAN)
            t += 0.005
            _, w = packet(t, 0, 0, pressure)
            result = ctrl.step(t, PoseSample(t, origin), w, pose(1, 0))
            self.assertFalse(result.consume_nominal)
            self.assertAlmostEqual(result.pose.position_m[0], 0.0)
            self.assertGreater(result.correction_m * sign, 0.0)

    def test_refuse_none_acknowledgement(self):
        demo = LineDemo(
            bench_config(),
            [packet(i * 0.005, 0, 0, 0) for i in range(-150, 1)],
            0.0,
            mock_fk,
            lambda p: None,
            lambda: True,
            max_policy_age_s=0.2,
        )
        demo.submit_prediction(np.zeros((10, 7)), 0, 0)
        r = demo.tick(0.005, *packet(0.005, 0, 0, 0))
        self.assertEqual(r.phase, ScanPhase.STOPPED)
        self.assertFalse(demo.summary()["active"])

    def test_late_sensor_is_blocked(self):
        report, _, _ = simulate(Scene("delayed", 3, 1, 6))
        self.assertFalse(report["passed"])
        self.assertIn("stale", report["reason"])
