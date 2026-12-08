#!/usr/bin/env python3
"""Correctness + coverage + memory verification for the RMQ query engine.

Runs all 400,000 queries through:
  1. the C block sparse-table engine (batched via ctypes), and
  2. the per-interval NumPy oracle  ``a[l:r].max()`` + ``argmax()``
     (the same call pattern used as the performance baseline).

Every returned value (exact float32 bits) and first-argmax index must match.
The tagged special queries additionally prove the required coverage:
negative-only intervals, exact constant plateaus and two equal spikes.

Writes results/verify_report.json and exits non-zero on any failure.
"""

from __future__ import annotations

import json
import os
import resource
import sys
import time
from pathlib import Path

# Single-threaded, deterministic timing environment (must precede numpy import).
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pressure_rmq import RMQEngine  # noqa: E402
from pressure_rmq.engine import TRACK_PATH, QUERY_PATH, QUERY_MANIFEST_PATH, DATA_DIR  # noqa: E402

RESULTS_DIR = ROOT / "results"


def pin_single_core() -> None:
    try:
        os.sched_setaffinity(0, {0})
    except (OSError, AttributeError):
        pass


def run_numpy_oracle(a: np.ndarray, pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    q = pairs.shape[0]
    ref_val = np.empty(q, dtype=np.float32)
    ref_idx = np.empty(q, dtype=np.int32)
    t0 = time.perf_counter()
    for k in range(q):
        l = int(pairs[k, 0])
        r = int(pairs[k, 1])
        seg = a[l:r]
        ref_val[k] = seg.max()
        ref_idx[k] = l + int(seg.argmax())
    return ref_val, ref_idx, time.perf_counter() - t0


def main() -> int:
    pin_single_core()
    RESULTS_DIR.mkdir(exist_ok=True)

    if not TRACK_PATH.exists() or not QUERY_PATH.exists():
        print("missing data; run: make data queries")
        return 2

    t_load0 = time.perf_counter()
    a = np.fromfile(TRACK_PATH, dtype=np.float32)
    pairs = np.fromfile(QUERY_PATH, dtype=np.int32).reshape(-1, 2)
    qman = json.loads(QUERY_MANIFEST_PATH.read_text())
    load_s = time.perf_counter() - t_load0

    n = int(a.shape[0])
    q = int(pairs.shape[0])
    print(f"[verify] track n={n:,} ({TRACK_PATH.stat().st_size:,} B)  queries q={q:,}  load={load_s:.3f}s")
    assert n == 16_000_000, n
    assert q == 400_000, q
    assert int(pairs[:, 0].min()) >= 0 and int(pairs[:, 1].max()) <= n
    w = pairs[:, 1] - pairs[:, 0]
    assert int(w.min()) >= 17 and int(w.max()) <= 4096, (int(w.min()), int(w.max()))
    assert not np.isnan(a).any() and not np.isinf(a).any()

    # ---- Engine build + batch --------------------------------------------
    t_build0 = time.perf_counter()
    engine = RMQEngine(a)
    build_s = time.perf_counter() - t_build0
    index_mib = engine.index_bytes / (1024 ** 2)
    print(f"[verify] engine built in {build_s*1e3:.2f} ms  "
          f"blocks={engine.block_count:,}  index={engine.index_bytes:,} B ({index_mib:.2f} MiB)")

    t_eng0 = time.perf_counter()
    eng_val, eng_idx = engine.query_batch(pairs)
    eng_s = time.perf_counter() - t_eng0
    print(f"[verify] engine batch: {eng_s*1e3:.2f} ms  "
          f"({q/eng_s:,.0f} queries/s, {q*float(w.mean())/eng_s/1e6:,.0f} M samples/s)")

    # ---- NumPy per-segment oracle (full 400k) -----------------------------
    print("[verify] running per-segment NumPy oracle over all 400k queries ...")
    ref_val, ref_idx, oracle_s = run_numpy_oracle(a, pairs)
    print(f"[verify] numpy oracle: {oracle_s:.3f} s  "
          f"({q/oracle_s:,.0f} queries/s)")

    # ---- Exact comparison --------------------------------------------------
    idx_mismatch = np.nonzero(eng_idx != ref_idx)[0]
    val_bits_eng = eng_val.view(np.uint32)
    val_bits_ref = ref_val.view(np.uint32)
    val_mismatch = np.nonzero(val_bits_eng != val_bits_ref)[0]

    # Cross-check: engine index must point at the reported value.
    gathered = a[eng_idx.astype(np.int64)]
    gather_bad = np.nonzero(gathered.view(np.uint32) != val_bits_eng)[0]

    # Every reported index must itself be the first argmax of its interval
    # (independent re-check via vectorized-ish per-query scan is the oracle
    # comparison above; here check tie semantics on tagged cases).
    ok = (len(idx_mismatch) == 0 and len(val_mismatch) == 0 and len(gather_bad) == 0)

    # ---- Special-case coverage assertions ---------------------------------
    special = qman["special"]
    by_cat: dict[str, list[dict]] = {}
    for rec in special:
        by_cat.setdefault(rec["category"], []).append(rec)

    coverage = {}
    coverage_ok = True

    def check(cond: bool, msg: str) -> None:
        nonlocal coverage_ok
        if not cond:
            coverage_ok = False
            print(f"[verify] COVERAGE FAIL: {msg}")

    # Negative-only intervals: oracle max strictly negative for the tagged
    # `negative` queries, and engine agrees (already globally compared).
    neg_recs = by_cat.get("negative", [])
    neg_confirmed = 0
    for rec in neg_recs:
        i = rec["index"]
        l, r = rec["l"], rec["r"]
        if float(ref_val[i]) < 0.0 and bool(np.all(a[l:r] < 0.0)):
            neg_confirmed += 1
    coverage["negative_queries"] = {"tagged": len(neg_recs), "confirmed_negative": neg_confirmed}
    check(neg_confirmed >= 120, f"negative coverage {neg_confirmed}/120")

    # Exact plateaus: every sample equal, engine returns the first index.
    plat_exact = by_cat.get("plateau_exact", [])
    plat_confirmed = 0
    for rec in plat_exact:
        i = rec["index"]
        l, r = rec["l"], rec["r"]
        seg = a[l:r]
        if bool(np.all(seg == seg[0])) and int(eng_idx[i]) == l and int(ref_idx[i]) == l:
            plat_confirmed += 1
    coverage["plateau_exact"] = {"tagged": len(plat_exact), "confirmed_constant": plat_confirmed}
    check(plat_confirmed >= 64, f"plateau coverage {plat_confirmed}/64")

    # Plateau inner/edge queries must also return their left boundary when
    # the window is itself constant.
    plat_inner_ok = 0
    for cat in ("plateau_inner", "plateau_edge"):
        for rec in by_cat.get(cat, []):
            i = rec["index"]
            l, r = rec["l"], rec["r"]
            seg = a[l:r]
            if bool(np.all(seg == seg[0])) and int(eng_idx[i]) == l:
                plat_inner_ok += 1
    coverage["plateau_subwindows_constant_first"] = plat_inner_ok
    check(plat_inner_ok >= 100, f"plateau sub-window first-index {plat_inner_ok}")

    # Two equal spikes: spanning queries must land on the EARLIER peak p1.
    pair_cats = ["spike_both_tight", "spike_both", "spike_both_wide"]
    pair_confirmed = 0
    pair_tie_exact = 0
    for cat in pair_cats:
        for rec in by_cat.get(cat, []):
            i = rec["index"]
            p1 = rec["expected_index"]
            p2 = rec["other_peak"]
            if int(a[p1].view(np.uint32)) == int(a[p2].view(np.uint32)) and float(a[p1]) > 0:
                pair_tie_exact += 1
                if int(eng_idx[i]) == p1 and int(ref_idx[i]) == p1:
                    pair_confirmed += 1
    coverage["equal_spike_span_queries"] = {
        "tie_pairs_verified": pair_tie_exact,
        "engine_returns_first_peak": pair_confirmed,
    }
    check(pair_tie_exact >= 480, f"equal spike ties verified {pair_tie_exact}/480")
    check(pair_confirmed >= 480, f"first-peak tie-break {pair_confirmed}/480")

    # Single-spike queries point at the intended peak.
    only_ok = 0
    for cat in ("spike_only_first", "spike_only_second"):
        for rec in by_cat.get(cat, []):
            i = rec["index"]
            if int(eng_idx[i]) == rec["expected_index"]:
                only_ok += 1
    coverage["single_spike_queries_correct"] = only_ok
    check(only_ok >= 320, f"single-spike queries {only_ok}/320")

    # Block-boundary and edge queries all matched the oracle globally; count.
    coverage["block_boundary_queries"] = len(by_cat.get("block_boundary", []))
    coverage["track_edge_queries"] = len(by_cat.get("track_edge_left", [])) + \
        len(by_cat.get("track_edge_right", []))
    check(coverage["block_boundary_queries"] >= 2000, "block boundary stress count")

    # ---- RSS ---------------------------------------------------------------
    peak_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mib = peak_rss_kb / 1024.0
    extra_index_mib = index_mib
    print(f"[verify] process peak RSS (ru_maxrss) = {peak_rss_mib:.1f} MiB; "
          f"engine index extra = {extra_index_mib:.2f} MiB")
    check(extra_index_mib < 160.0, f"engine index RSS {extra_index_mib:.1f} MiB >= 160")

    engine.close()

    report = {
        "status": "PASS" if ok and coverage_ok else "FAIL",
        "n_samples": n,
        "n_queries": q,
        "width_range": [int(w.min()), int(w.max())],
        "mismatches": {
            "index": int(len(idx_mismatch)),
            "value_bits": int(len(val_mismatch)),
            "gather": int(len(gather_bad)),
            "first_index_examples": [int(x) for x in idx_mismatch[:10]],
        },
        "timing_s": {
            "engine_batch": eng_s,
            "numpy_per_segment_oracle": oracle_s,
            "correctness_speedup_vs_oracle": oracle_s / eng_s if eng_s > 0 else None,
            "engine_build": build_s,
            "load": load_s,
        },
        "memory_mib": {
            "engine_index": extra_index_mib,
            "process_peak_rss": peak_rss_mib,
        },
        "coverage": coverage,
        "category_counts": qman["category_counts"],
    }
    (RESULTS_DIR / "verify_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    if ok and coverage_ok:
        print("[verify] PASS: all 400,000 values/positions match per-interval NumPy; "
              "special coverage confirmed.")
        print(f"[verify] correctness-only batch ratio oracle/engine = {oracle_s/eng_s:.2f}x")
        return 0
    print("[verify] FAIL")
    if len(idx_mismatch):
        print("  first index mismatches at query rows:", idx_mismatch[:10].tolist())
    if len(val_mismatch):
        print("  first value mismatches at query rows:", val_mismatch[:10].tolist())
    return 1


if __name__ == "__main__":
    sys.exit(main())
