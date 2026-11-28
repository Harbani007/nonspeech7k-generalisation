import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from compare_models import boot_samples, ci, macro_recall, paired_rows, prefix, verdict  # noqa: E402


class PureTest(unittest.TestCase):
    def test_verdict(self):
        self.assertEqual(verdict(0.01, 0.05, 0.03, -1), "opposite effect")
        self.assertEqual(verdict(-0.05, -0.01, -0.03, -1), "supported")
        self.assertEqual(verdict(-0.02, 0.05, 0.01, -1), "no detectable difference")
        self.assertEqual(verdict(0.01, 0.05, 0.03, 0), "difference detected")
        self.assertEqual(verdict(0.0, 0.05, 0.03, 0), "no detectable difference")  # a CI touching 0 does not exclude it

    def test_prefix(self):
        self.assertEqual(prefix("whisper_ft_source_disjoint_standard_s2"), "whisper_ft_source_disjoint_standard")

    def test_macro_recall(self):
        y = np.array([0, 0, 1, 1, 2])
        self.assertAlmostEqual(macro_recall(y, np.array([1, 0, 1, 1, 0.0])), (0.5 + 1 + 0) / 3)

    def test_boot_resamples_groups_not_clips(self):
        groups = np.repeat(np.arange(20), 5)
        sizes = []

        def stat(ix):
            sizes.append(len(ix))
            return [float(len(ix))]
        point, B = boot_samples(stat, groups, n=50)
        self.assertEqual(point[0], 100)
        self.assertTrue(all(s % 5 == 0 for s in sizes))  # whole recordings are drawn

    def test_paired_diff_detects_shift_and_null(self):
        rng = np.random.default_rng(0)
        groups = np.repeat(np.arange(60), 4)
        base = rng.random(len(groups))
        fa = {"ref": lambda ix: float(base[ix].mean()), "a": lambda ix: float(base[ix].mean() + 0.2),
              "b": lambda ix: float(base[ix].mean())}
        rows = paired_rows("X", "m", fa, groups, {"ref": "REF", "a": "A", "b": "B"}, "ref", 0, 200)
        d = {r["comparison"]: r for r in rows}
        self.assertEqual(d["A - REF"]["verdict"], "difference detected")
        self.assertAlmostEqual(d["A - REF"]["estimate"], 0.2, places=6)
        self.assertEqual(d["B - REF"]["verdict"], "no detectable difference")
        lo, hi = ci(np.arange(101.0), 95)
        self.assertAlmostEqual(lo, 2.5)
        self.assertAlmostEqual(hi, 97.5)


if __name__ == "__main__":
    unittest.main()
