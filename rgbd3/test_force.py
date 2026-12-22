"""Time-weighted force threshold and signal integrity regression tests."""

import unittest
import numpy as np
from force_qc import assess


class ForceTests(unittest.TestCase):
    def example(self):
        # Sample every 5 ms. First second unloaded, second second under pressure.
        rows = np.zeros((401, 10))
        rows[:, :3] = np.arange(401)[:, None] * 5_000_000
        rows[:, 3] = 0.25
        rows[:, 6] = 1
        rows[200:360, 3] += 3
        rows[280:360, 3] += 5
        rows[200:, 7] = np.arange(201) * 0.1
        return rows

    def test_exact_80_percent_includes_both_endpoints(self):
        rows = self.example()
        report = assess(rows, (0, 0.8), (1, 2))
        self.assertTrue(report["pressure_fraction_pass"])
        self.assertAlmostEqual(report["in_band_pct"], 80)
        self.assertEqual(report["review"], [])
        rows[359, 3] += 1
        report = assess(rows, (0, 0.8), (1, 2))
        self.assertFalse(report["pressure_fraction_pass"])
        self.assertTrue(report["review"])

    def test_missing_samples_not_scored(self):
        with self.assertRaises(ValueError):
            assess(np.delete(self.example(), np.arange(241, 247), axis=0), (0, 0.8), (1, 2))
