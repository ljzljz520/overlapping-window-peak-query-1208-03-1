"""Differential tests for the settlement core against the manual oracle.

Run:  python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pressure_rmq.settlement import (  # noqa: E402
    ReservationStore, Ledger, union_len, STORE_FIELDS,
)
from pressure_rmq.settlement_oracle import (  # noqa: E402
    bill_totals_per_sample, painted_duration,
)


def make_store(rows: list[dict]) -> ReservationStore:
    cols = {name: np.array([r[name] for r in rows], dtype=np.int64) for name in STORE_FIELDS}
    return ReservationStore(cols)


class TestUnionSemantics(unittest.TestCase):
    def test_empty_and_disjoint(self) -> None:
        self.assertEqual(union_len([], []), 0)
        self.assertEqual(union_len([5], [5]), 0)        # empty
        self.assertEqual(union_len([6], [4]), 0)        # inverted
        self.assertEqual(union_len([0, 10], [4, 14]), 8)

    def test_overlap_and_adjacency(self) -> None:
        # Two overlapping intervals charge the union once.
        self.assertEqual(union_len([0, 2], [4, 6]), 6)
        # Adjacent intervals [0,4)[4,8) merge to 8 without a gap.
        self.assertEqual(union_len([0, 4], [4, 8]), 8)
        # Nested interval contributes nothing new.
        self.assertEqual(union_len([0, 1], [10, 5]), 10)

    def test_manual_bitmap_agrees(self) -> None:
        rng = np.random.default_rng(7)
        for _ in range(200):
            n = int(rng.integers(0, 12))
            spans = [(int(rng.integers(0, 50)), int(rng.integers(0, 50))) for _ in range(n)]
            starts = [s for s, _ in spans]
            ends = [e for _, e in spans]
            self.assertEqual(union_len(starts, ends), painted_duration(spans))


class TestBills(unittest.TestCase):
    def test_one_bill_per_student_bench(self) -> None:
        rows = [
            {"student": 1, "bench": 2, "submitted_start": 0, "submitted_end": 100,
             "actual_start": 0, "actual_end": 60},
            {"student": 1, "bench": 2, "submitted_start": 50, "submitted_end": 150,
             "actual_start": 50, "actual_end": 100},
            {"student": 1, "bench": 3, "submitted_start": 0, "submitted_end": 100,
             "actual_start": 10, "actual_end": 40},
            {"student": 2, "bench": 2, "submitted_start": 0, "submitted_end": 100,
             "actual_start": 20, "actual_end": 30},
        ]
        store = make_store(rows)
        led = Ledger(store, nthreads=1)
        try:
            bills = {(b.student, b.bench): b for b in led.bills()}
            self.assertEqual(set(bills), {(1, 2), (1, 3), (2, 2)})
            # (1,2): [0,60) U [50,100) = [0,100) -> 100
            self.assertEqual(bills[(1, 2)].duration, 100)
            self.assertEqual(bills[(1, 3)].duration, 30)
            self.assertEqual(bills[(2, 2)].duration, 10)
        finally:
            led.close()

    def test_empty_bills_zero(self) -> None:
        rows = [
            {"student": 3, "bench": 1, "submitted_start": 0, "submitted_end": 10,
             "actual_start": 5, "actual_end": 5},
            {"student": 3, "bench": 1, "submitted_start": 0, "submitted_end": 10,
             "actual_start": 9, "actual_end": 2},
        ]
        store = make_store(rows)
        led = Ledger(store, nthreads=1)
        try:
            b = led.bills()[0]
            self.assertEqual((b.duration, b.n_empty, b.n_charged), (0, 2, 0))
        finally:
            led.close()

    def test_confirm_edit_stays_consistent(self) -> None:
        rng = np.random.default_rng(11)
        n = 400
        rows = []
        for _ in range(n):
            s = int(rng.integers(0, 2000))
            e = s + int(rng.integers(0, 80))
            rows.append({
                "student": int(rng.integers(0, 4)),
                "bench": int(rng.integers(0, 3)),
                "submitted_start": s, "submitted_end": e,
                "actual_start": s, "actual_end": e,
            })
        store = make_store(rows)
        led = Ledger(store, nthreads=1)
        try:
            ref = {(b.student, b.bench): b for b in led.bills()}
            for _ in range(120):
                i = int(rng.integers(0, n))
                s = int(rng.integers(0, 2100))
                e = s + int(rng.integers(-10, 90))  # may be empty
                if e < 0:
                    e = 0
                bill = led.confirm(i, s, e)
                self.assertEqual((bill.student, bill.bench), store.key(i))
                # Independent per-sample recompute of this bill from the store.
                k = store.key(i)
                want = bill_totals_per_sample(
                    {"student": int(store.cols["student"][j]),
                     "bench": int(store.cols["bench"][j]),
                     "actual_start": int(store.cols["actual_start"][j]),
                     "actual_end": int(store.cols["actual_end"][j])}
                    for j in range(n) if store.key(j) == k
                )[k]
                self.assertEqual(bill.duration, want["duration"], f"key {k}")
                self.assertEqual(bill.n_empty, want["n_empty"], f"key {k}")
                ref[k] = bill
        finally:
            led.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
