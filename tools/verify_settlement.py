#!/usr/bin/env python3
"""Acceptance verification for lab-bench occupancy settlement.

Checks, against the 1M-reservation / 100-bill dataset in data/:

  1. Cold-open: the C ledger's per-bill duration and reservation/empty counts
     match the manifest's NumPy-union reference.
  2. Manual per-sample oracle: for all 100 bills, paint every reservation's
     loaded samples into a bitmap and count distinct samples; must equal the
     ledger (the "人工逐采样点核算" result).
  3. No charge without load: empty reservations never bill; a group made only
     of empty rows bills exactly 0.
  4. Overlap billed once: a bill's union never exceeds the sum of its charged
     widths and never exceeds the painted sample count.
  5. Re-open invariance: rebuilding the ledger without touching any actual
     interval yields identical bills (drag/view cannot create charges).

Writes results/settlement_verify_report.json; exits non-zero on failure.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pressure_rmq.settlement import (  # noqa: E402
    ReservationStore, Ledger, RESERVATIONS_PATH, RESERVATIONS_MANIFEST_PATH,
)
from pressure_rmq.settlement_oracle import (  # noqa: E402
    bill_totals_per_sample,
)
from pressure_rmq import RMQEngine  # noqa: E402
from pressure_rmq.engine import TRACK_PATH  # noqa: E402

RESULTS_DIR = ROOT / "results"


def main() -> int:
    RESULTS_DIR.mkdir(exist_ok=True)
    if not RESERVATIONS_PATH.exists() or not RESERVATIONS_MANIFEST_PATH.exists():
        print("missing reservations; run: make data")
        return 2

    man = json.loads(RESERVATIONS_MANIFEST_PATH.read_text())
    n_expected = int(man["n_reservations"])

    t_load0 = time.perf_counter()
    store = ReservationStore.from_file()
    load_s = time.perf_counter() - t_load0
    assert store.n == n_expected, store.n

    t_cold0 = time.perf_counter()
    led = Ledger(store, nthreads=0)
    cold_build_s = time.perf_counter() - t_cold0
    try:
        bills = led.bills()
        print(f"[verify] cold ledger: bills={led.n_bills:,} records={led.n_records:,} "
              f"threads={led.nthreads_used} build={cold_build_s*1e3:.2f}ms "
              f"load={load_s:.3f}s")

        exp = {(b["student"], b["bench"]): b for b in man["expected_bills"]}
        got = {(b.student, b.bench): b for b in bills}
        if len(got) != len(exp):
            print(f"[verify] FAIL bill count {len(got)} != {len(exp)}")
            return 1

        mism = 0
        for k, e in exp.items():
            g = got.get(k)
            if g is None or (g.duration, g.n_reservations, g.n_empty, g.n_charged) != (
                    e["duration"], e["n_reservations"], e["n_empty"], e["n_charged"]):
                mism += 1
                if mism <= 5:
                    print(f"[verify] MISMATCH {k}: ledger={g} reference={e}")

        # ---- Manual per-sample bitmap oracle over all 100 bills ----------
        print("[verify] painting every loaded sample per bill (manual oracle) ...")
        t_or0 = time.perf_counter()
        cols = store.cols
        rows = (
            {
                "student": int(cols["student"][i]),
                "bench": int(cols["bench"][i]),
                "actual_start": int(cols["actual_start"][i]),
                "actual_end": int(cols["actual_end"][i]),
            }
            for i in range(store.n)
        )
        oracle = bill_totals_per_sample(rows)
        oracle_s = time.perf_counter() - t_or0

        oracle_mism = 0
        for k, ref in oracle.items():
            g = got.get(k)
            if g is None or g.duration != ref["duration"] or \
                    g.n_empty != ref["n_empty"] or g.n_charged != ref["n_charged"]:
                oracle_mism += 1
                if oracle_mism <= 5:
                    print(f"[verify] ORACLE MISMATCH {k}: ledger={g} painted={ref}")

        # ---- Empty-only groups must bill 0 --------------------------------
        empty_only = [k for k, e in exp.items() if e["n_charged"] == 0]
        empty_nonzero = sum(1 for k in empty_only if got[k].duration != 0)

        # ---- Overlap: union <= sum of charged widths ----------------------
        widths: dict[tuple[int, int], int] = {}
        for i in range(store.n):
            k = (int(cols["student"][i]), int(cols["bench"][i]))
            s = int(cols["actual_start"][i]); e = int(cols["actual_end"][i])
            if e > s:
                widths[k] = widths.get(k, 0) + (e - s)
        overlap_viol = sum(
            1 for k, e in exp.items()
            if got[k].duration > widths.get(k, 0) or got[k].duration > e["duration"]
        )

        # ---- Waveform drag/view invariance ---------------------------------
        # Actually drag the waveform over the whole track (RMQ queries +
        # decimation, exactly what the viewer does on pointer move) and prove
        # no charge changed: only confirm writes actual intervals.
        drag_checks = 0
        drag_changed = 0
        if TRACK_PATH.exists():
            track = np.fromfile(TRACK_PATH, dtype=np.float32)
            eng = RMQEngine(track)
            rng = np.random.default_rng(901)
            before = {(b.student, b.bench): b.duration for b in bills}
            try:
                for _ in range(2000):
                    l = int(rng.integers(0, track.size - 4096))
                    w = int(rng.integers(17, 4097))
                    r = l + w
                    eng.query(l, r)
                    eng.decimate(l, r, 128)
                    drag_checks += 1
                after = {(b.student, b.bench): b.duration for b in led.bills()}
                drag_changed = sum(1 for k in before if before[k] != after[k])
            finally:
                eng.close()
            del track

        # ---- Re-open invariance --------------------------------------------
        led2 = Ledger(ReservationStore.from_file(), nthreads=0)
        try:
            stable = all(
                (a.duration, a.n_reservations) == (b2.duration, b2.n_reservations)
                for a, b2 in zip(bills, led2.bills())
            )
        finally:
            led2.close()

        ok = (mism == 0 and oracle_mism == 0 and empty_nonzero == 0
              and overlap_viol == 0 and stable and drag_changed == 0)
        report = {
            "status": "PASS" if ok else "FAIL",
            "n_reservations": store.n,
            "n_bills": led.n_bills,
            "n_expected_bills": len(exp),
            "manifest_mismatches": mism,
            "manual_per_sample_mismatches": oracle_mism,
            "empty_only_groups": len(empty_only),
            "empty_groups_billed_nonzero": empty_nonzero,
            "overlap_double_charge_violations": overlap_viol,
            "waveform_drag_metrics_checked": drag_checks,
            "bills_changed_by_drag": drag_changed,
            "reopen_stable": stable,
            "timing_s": {
                "load": load_s,
                "cold_build": cold_build_s,
                "manual_per_sample_oracle": oracle_s,
            },
            "max_bill_duration": max(b.duration for b in bills),
            "total_union_samples": sum(b.duration for b in bills),
            "n_empty_reservations": sum(b.n_empty for b in bills),
            "n_charged_reservations": sum(b.n_charged for b in bills),
            "threads_used": led.nthreads_used,
        }
        (RESULTS_DIR / "settlement_verify_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n")

        if ok:
            print(f"[verify] PASS: {led.n_bills} bills match manifest AND the "
                  f"painted per-sample oracle; empty loads bill 0; overlapping "
                  f"reservations charged once; reopen stable.")
            print(f"[verify] manual oracle took {oracle_s:.2f}s")
            return 0
        print("[verify] FAIL")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 1
    finally:
        led.close()


if __name__ == "__main__":
    sys.exit(main())
