#!/usr/bin/env python3
"""Memory footprint check for the RMQ engine.

Runs in a fresh process: loads the 64 MiB track exactly as the benchmark does,
builds the index, exercises it, then reports:
  * engine index extra bytes (the structure the query器 adds on top of the
    track itself) -- must be < 160 MiB by the task contract;
  * process VmRSS / peak RSS for context.

Writes results/rss_report.json.
"""

from __future__ import annotations

import json
import os
import resource
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pressure_rmq import RMQEngine  # noqa: E402
from pressure_rmq.engine import TRACK_PATH, QUERY_PATH  # noqa: E402

RESULTS_DIR = ROOT / "results"
EXTRA_GATE_MIB = 160.0


def read_status() -> dict[str, int]:
    out: dict[str, int] = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            parts = v.strip().split()
            if len(parts) >= 2 and parts[1] == "kB":
                out[k] = int(parts[0])
    return out


def main() -> int:
    RESULTS_DIR.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    a = np.fromfile(TRACK_PATH, dtype=np.float32)
    pairs = np.fromfile(QUERY_PATH, dtype=np.int32).reshape(-1, 2)
    engine = RMQEngine(a)
    vals, idxs = engine.query_batch(pairs[:50000])  # touch index + data pages
    assert vals.shape == (50000,) and idxs.shape == (50000,)
    build_query_s = time.perf_counter() - t0

    status = read_status()
    peak_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    index_mib = engine.index_bytes / (1024 ** 2)
    track_mib = a.nbytes / (1024 ** 2)
    report = {
        "engine_index_extra_mib": round(index_mib, 3),
        "track_mib": round(track_mib, 1),
        "process_vm_rss_mib": round(status.get("VmRSS", 0) / 1024, 1),
        "process_vm_peak_mib": round(status.get("VmPeak", 0) / 1024, 1),
        "process_ru_maxrss_mib": round(peak_rss_kb / 1024, 1),
        "rss_anon_mib": round(status.get("RssAnon", 0) / 1024, 1),
        "rss_file_mib": round(status.get("RssFile", 0) / 1024, 1),
        "extra_gate_mib": EXTRA_GATE_MIB,
        "extra_pass": index_mib < EXTRA_GATE_MIB,
        "warmup_seconds": round(build_query_s, 3),
    }
    (RESULTS_DIR / "rss_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[rss] engine index extra = {index_mib:.2f} MiB  (gate < {EXTRA_GATE_MIB:.0f}) "
          f"-> {'PASS' if report['extra_pass'] else 'FAIL'}")
    print(f"[rss] track={track_mib:.1f} MiB  VmRSS={report['process_vm_rss_mib']} MiB  "
          f"ru_maxrss={report['process_ru_maxrss_mib']} MiB  "
          f"(RssAnon={report['rss_anon_mib']}, RssFile={report['rss_file_mib']})")
    engine.close()
    return 0 if report["extra_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
