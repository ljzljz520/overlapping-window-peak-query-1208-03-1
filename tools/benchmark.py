#!/usr/bin/env python3
"""Single-core same-machine benchmark:

  baseline : 400,000 per-interval NumPy calls, ``a[l:r].max()`` and
             ``a[l:r].argmax()`` (the specified reference method);
  engine   : one batched ctypes call into the C block sparse-table engine.

The process is pinned to one CPU and NumPy/BLAS thread pools are forced to
one thread, so both sides run single-core on the same machine.  Timing uses
median of several alternating repeats; the required gate is
``median(baseline) / median(engine) >= 6``.

Writes results/benchmark.json.
"""

from __future__ import annotations

import json
import os
import resource
import statistics
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pressure_rmq import RMQEngine  # noqa: E402
from pressure_rmq.engine import TRACK_PATH, QUERY_PATH  # noqa: E402

RESULTS_DIR = ROOT / "results"
ROUNDS = int(os.environ.get("BENCH_ROUNDS", "5"))
WARMUP = int(os.environ.get("BENCH_WARMUP", "1"))


def pin_single_core() -> str:
    try:
        os.sched_setaffinity(0, {0})
        return "cpu0"
    except (OSError, AttributeError):
        return "unpinned"


def baseline_max_argmax(a: np.ndarray, pairs: np.ndarray,
                         vals: np.ndarray, idxs: np.ndarray) -> None:
    """Reference baseline: one NumPy max + one NumPy argmax per interval."""
    q = pairs.shape[0]
    for k in range(q):
        l = int(pairs[k, 0])
        r = int(pairs[k, 1])
        seg = a[l:r]
        vals[k] = seg.max()
        idxs[k] = l + int(seg.argmax())


def baseline_argmax_only(a: np.ndarray, pairs: np.ndarray,
                          vals: np.ndarray, idxs: np.ndarray) -> None:
    """Faster natural NumPy variant: single argmax pass, value from array."""
    q = pairs.shape[0]
    for k in range(q):
        l = int(pairs[k, 0])
        r = int(pairs[k, 1])
        seg = a[l:r]
        ai = int(seg.argmax())
        idxs[k] = l + ai
        vals[k] = seg[ai]


def time_fn(fn, *args) -> float:
    t0 = time.perf_counter()
    fn(*args)
    return time.perf_counter() - t0


def main() -> int:
    RESULTS_DIR.mkdir(exist_ok=True)
    pin = pin_single_core()
    print(f"[bench] pinning: {pin}; threads env=1; rounds={ROUNDS} warmup={WARMUP}")

    a = np.fromfile(TRACK_PATH, dtype=np.float32)
    pairs = np.fromfile(QUERY_PATH, dtype=np.int32).reshape(-1, 2)
    q = pairs.shape[0]
    mean_w = float((pairs[:, 1] - pairs[:, 0]).mean())
    print(f"[bench] track={a.shape[0]:,} float32 ({a.nbytes/1e6:.1f} MB)  "
          f"queries={q:,} mean_width={mean_w:.0f}")

    engine = RMQEngine(a)
    print(f"[bench] engine index={engine.index_bytes/1024**2:.2f} MiB "
          f"blocks={engine.block_count:,}")

    ref_v = np.empty(q, np.float32)
    ref_i = np.empty(q, np.int32)
    alt_v = np.empty(q, np.float32)
    alt_i = np.empty(q, np.int32)

    # Warmup (also warms page caches and ctypes paths).
    for _ in range(WARMUP):
        baseline_max_argmax(a, pairs, ref_v, ref_i)
        ev, ei = engine.query_batch(pairs)
    baseline_argmax_only(a, pairs, alt_v, alt_i)

    base_times: list[float] = []
    alt_times: list[float] = []
    eng_times: list[float] = []

    for r in range(ROUNDS):
        tb = time_fn(baseline_max_argmax, a, pairs, ref_v, ref_i)
        te = time_fn(engine.query_batch, pairs)
        ta = time_fn(baseline_argmax_only, a, pairs, alt_v, alt_i)
        base_times.append(tb)
        eng_times.append(te)
        alt_times.append(ta)
        print(f"[bench] round {r+1}/{ROUNDS}: baseline(max+argmax)={tb*1000:8.1f} ms  "
              f"argmax-only={ta*1000:8.1f} ms  engine={te*1000:7.1f} ms  "
              f"ratio={tb/te:5.2f}x")

    # Correctness of the timed engine outputs against the last baseline run.
    ev, ei = engine.query_batch(pairs)
    mismatch = int((ei != ref_i).sum() + (ev.view(np.uint32) != ref_v.view(np.uint32)).sum())
    assert mismatch == 0, f"benchmark outputs disagree with baseline: {mismatch} mismatches"
    assert (ei == alt_i).all(), "engine disagrees with argmax-only baseline"

    base_med = statistics.median(base_times)
    alt_med = statistics.median(alt_times)
    eng_med = statistics.median(eng_times)
    base_min = min(base_times)
    eng_min = min(eng_times)
    speedup_med = base_med / eng_med
    speedup_best = base_min / eng_min
    speedup_vs_argmax = alt_med / eng_med

    peak_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    print("\n================ benchmark summary (single core, same machine) ================")
    print(f" baseline per-segment NumPy max+argmax : median {base_med*1000:8.1f} ms "
          f"(min {base_min*1000:.1f})  {q/base_med:,.0f} q/s")
    print(f" baseline per-segment NumPy argmax only: median {alt_med*1000:8.1f} ms "
          f"({q/alt_med:,.0f} q/s)")
    print(f" C block sparse-table batch engine      : median {eng_med*1000:8.1f} ms "
          f"(min {eng_min*1000:.1f})  {q/eng_med:,.0f} q/s")
    print(f" speedup (required, vs max+argmax)     : median {speedup_med:6.2f}x   "
          f"best-round {speedup_best:6.2f}x   gate >= 6x -> "
          f"{'PASS' if speedup_med >= 6.0 else 'FAIL'}")
    print(f" speedup vs fastest argmax-only baseline: {speedup_vs_argmax:6.2f}x")
    print(f" process peak RSS {peak_rss_mib:.1f} MiB; engine index extra "
          f"{engine.index_bytes/1024**2:.2f} MiB (gate < 160 MiB extra)")
    print("============================================================================")

    report = {
        "machine": {"cpu_count": os.cpu_count(), "affinity": pin,
                    "platform": sys.platform, "python": sys.version.split()[0],
                    "numpy": np.__version__},
        "workload": {"n_samples": int(a.shape[0]), "n_queries": q,
                     "mean_width": mean_w, "width_range": [17, 4096]},
        "rounds": ROUNDS,
        "times_ms": {
            "baseline_max_argmax": [t * 1000 for t in base_times],
            "baseline_argmax_only": [t * 1000 for t in alt_times],
            "engine_batch": [t * 1000 for t in eng_times],
        },
        "median_ms": {
            "baseline_max_argmax": base_med * 1000,
            "baseline_argmax_only": alt_med * 1000,
            "engine_batch": eng_med * 1000,
        },
        "speedup": {
            "median_vs_max_argmax": speedup_med,
            "best_vs_max_argmax": speedup_best,
            "median_vs_argmax_only": speedup_vs_argmax,
            "required_min": 6.0,
            "pass": speedup_med >= 6.0,
        },
        "throughput_qps": {
            "baseline_max_argmax": q / base_med,
            "engine_batch": q / eng_med,
        },
        "memory_mib": {
            "engine_index_extra": engine.index_bytes / 1024 ** 2,
            "process_peak_rss": peak_rss_mib,
            "extra_gate_mib": 160,
            "extra_pass": engine.index_bytes / 1024 ** 2 < 160,
        },
        "correctness_mismatches": mismatch,
    }
    (RESULTS_DIR / "benchmark.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"[bench] wrote {RESULTS_DIR / 'benchmark.json'}")

    engine.close()
    return 0 if speedup_med >= 6.0 else 1


if __name__ == "__main__":
    sys.exit(main())
