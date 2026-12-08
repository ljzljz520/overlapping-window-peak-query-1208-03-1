"""Small differential tests for the RMQ engine against per-interval NumPy.

Run:  python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pressure_rmq import RMQEngine  # noqa: E402


class TestRMQSemantics(unittest.TestCase):
    def assert_matches_numpy(self, a: np.ndarray, pairs: np.ndarray) -> None:
        eng = RMQEngine(a)
        try:
            vals, idxs = eng.query_batch(pairs)
            for k, (l, r) in enumerate(pairs):
                seg = a[int(l):int(r)]
                ref_idx = int(l) + int(seg.argmax())
                ref_val = float(seg.max())
                self.assertEqual(int(idxs[k]), ref_idx,
                                 f"index mismatch pair {k} [{l},{r})")
                self.assertEqual(vals[k].view(np.uint32),
                                 np.float32(ref_val).view(np.uint32),
                                 f"value bits mismatch pair {k} [{l},{r})")
                # Single-query API must agree with the batch.
                sv, si = eng.query(int(l), int(r))
                self.assertEqual(si, ref_idx)
                self.assertEqual(np.float32(sv).view(np.uint32),
                                 np.float32(ref_val).view(np.uint32))
        finally:
            eng.close()

    def test_known_ties_and_negatives(self) -> None:
        a = np.array([
            -5.0, -5.0, -1.0, -1.0, -1.0,   # negative runs + tied max within neg
            0.0, 0.0, 0.0, 0.0, 0.0,        # fully equal segment
            7.25, 7.25, 3.0, 7.25,          # two equal spikes, first at 10
            -42.0, -100.0, -42.0,          # negative equal peaks
            1e-6, 1e-6,
        ], dtype=np.float32)
        pairs = np.array([
            [0, 5],     # max -1 at 2 (first of three)
            [5, 10],    # all zero -> first index 5
            [10, 14],   # equal 7.25 at 10 and 11 and 13 -> first 10
            [10, 12],   # two equal spikes at 10,11 -> 10
            [11, 14],   # spikes at 11 and 13 -> 11
            [14, 17],   # -42 ties at 14,16 -> 14
            [15, 17],   # [-100,-42] -> 16
            [17, 19],   # tiny equal -> 17
            [0, 1], [18, 19], [9, 10],
        ], dtype=np.int32)
        self.assert_matches_numpy(a, pairs)
        eng = RMQEngine(a)
        try:
            v, i = eng.query(10, 14)
            self.assertEqual(i, 10)
            self.assertEqual(v, np.float32(7.25))
            v, i = eng.query(5, 10)
            self.assertEqual(i, 5)
        finally:
            eng.close()

    def test_random_small_differential(self) -> None:
        rng = np.random.default_rng(1234)
        for n in (1, 2, 16, 17, 63, 64, 65, 127, 128, 129, 300, 1000):
            a = rng.normal(0, 10, size=n).astype(np.float32)
            # Inject exact ties.
            if n >= 4:
                a[3] = a[1] = np.float32(999.0)
            pairs = []
            for _ in range(300):
                l = int(rng.integers(0, n))
                r = int(rng.integers(l + 1, n + 1))
                pairs.append([l, r])
            self.assert_matches_numpy(a, np.array(pairs, dtype=np.int32))

    def test_large_random_widths_within_band(self) -> None:
        rng = np.random.default_rng(99)
        n = 200_000
        a = rng.normal(0, 5, size=n).astype(np.float32)
        pairs = []
        for _ in range(2000):
            w = int(rng.integers(17, 4097))
            l = int(rng.integers(0, n - w))
            pairs.append([l, l + w])
        self.assert_matches_numpy(a, np.array(pairs, dtype=np.int32))

    def test_decimate_shape_and_bounds(self) -> None:
        a = np.arange(1000, dtype=np.float32)
        eng = RMQEngine(a)
        try:
            mn, mx = eng.decimate(0, 1000, 100)
            self.assertEqual(mn.shape, (100,))
            self.assertEqual(mx.shape, (100,))
            self.assertEqual(float(mx.max()), 999.0)
            self.assertEqual(float(mn.min()), 0.0)
            mn2, mx2 = eng.decimate(100, 200, 10)
            self.assertEqual(float(mn2[0]), 100.0)
            self.assertEqual(float(mx2[-1]), 199.0)
        finally:
            eng.close()

    def test_out_of_range_raises(self) -> None:
        eng = RMQEngine(np.zeros(10, dtype=np.float32))
        try:
            with self.assertRaises(IndexError):
                eng.query(0, 11)
            with self.assertRaises(IndexError):
                eng.query(5, 4)
        finally:
            eng.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
