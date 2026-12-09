#!/usr/bin/env python3
"""Performance acceptance for lab-bench occupancy settlement.

Gates (all measured on the deterministic 1M-reservation / 100-bill dataset):
  * cold open of the whole class ledger, 4 cores:  < 1.5 s
  * single reservation edit -> related student sees updated bill P95 < 40 ms
  * peak extra resident memory during the run:    < 180 MiB

Cold-open timing is the full path a server takes when it starts: read the
store, cold-build the C ledger, and materialize the bill list.  Edit latency
is the teacher-confirming one reservation's loaded interval and recomputing
that student's bill, repeated over a randomized sample of edits.

Writes results/settlement_bench.json.
"""

from __future__ import annotations

import json
import os
import resource
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pressure_rmq.settlement import (  # noqa: E402
    ReservationStore, Ledger, RESERVATIONS_PATH,
)

RESULTS_DIR = ROOT / "results"
COLD_GATE_S = 1.5
EDIT_P95_GATE_MS = 40.0
EXTRA_RSS_GATE_MIB = 180.0
EDIT_STEPS = 3000
COLD_ROUNDS = 3


def pin_four_cores() -> str:
    try:
        avail = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, set(avail[:4]))
        return ",".join(str(c) for c in avail[:4])
    except (OSError, AttributeError):
        return "unpinned"


def percentile(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    c = sorted(xs)
    k = min(len(c) - 1, int(np.ceil(p / 100.0 * len(c))) - 1)
    return c[k]


def extra_rss_mib() -> float:
    """Current VmRSS for context (the gate uses peak RSS of the process)."""
    status = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            parts = v.strip().split()
            if len(parts) >= 2 and parts[1] == "kB":
                status[k] = int(parts[0])
    return status.get("VmRSS", 0) / 1024.0


def free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def wait_ready(url: str, timeout_s: float = 20.0) -> None:
    deadline = time.time() + timeout_s
    last = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url + "/api/settlement/meta", timeout=1) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:
            last = exc
            time.sleep(0.1)
    raise RuntimeError(f"server did not become ready: {last}")


def measure_http_edits(records: np.ndarray, starts: np.ndarray,
                       lens: np.ndarray) -> dict | None:
    """Confirm each edit over real HTTP and time until the new bill is returned.

    This is the path a related student's billing page takes to see the new
    charge: POST /api/settlement/confirm, whose response carries the updated
    duration.  The server is spawned cold so the timing includes the live
    request/route/serialization stack.
    """
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    log_path = RESULTS_DIR / "settlement_server.log"
    log = open(log_path, "wb")
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "viewer" / "server.py"),
         "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy())
    try:
        wait_ready(url)
        lat_ms: list[float] = []
        for k in range(EDIT_STEPS):
            body = json.dumps({
                "record": int(records[k]),
                "actual_start": int(starts[k]),
                "actual_end": int(starts[k]) + int(lens[k]),
            }).encode()
            req = urllib.request.Request(
                url + "/api/settlement/confirm", data=body,
                headers={"Content-Type": "application/json"}, method="POST")
            t0 = time.perf_counter_ns()
            with urllib.request.urlopen(req, timeout=10) as resp:
                d = json.loads(resp.read())
            dt_ms = (time.perf_counter_ns() - t0) / 1e6
            if not (d.get("student") is not None and d.get("duration") is not None):
                raise RuntimeError(f"bad confirm response: {d}")
            lat_ms.append(dt_ms)
        p50 = percentile(lat_ms, 50)
        p95 = percentile(lat_ms, 95)
        p99 = percentile(lat_ms, 99)
        rep = {
            "steps": len(lat_ms),
            "p50_ms": p50,
            "p95_ms": p95,
            "p99_ms": p99,
            "max_ms": max(lat_ms),
            "gate_p95_ms": EDIT_P95_GATE_MS,
            "pass": p95 < EDIT_P95_GATE_MS,
        }
        print(f"[bench] edit latency (HTTP confirm->bill): P50={p50:.3f} ms "
              f"P95={p95:.3f} ms P99={p99:.3f} ms max={max(lat_ms):.3f} ms "
              f"(gate P95 < {EDIT_P95_GATE_MS:.0f} ms)")
        return rep
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log.close()


def cold_open_seconds(rounds: int) -> list[float]:
    """Time: read store + build ledger + materialize bills. Fresh each round."""
    times: list[float] = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        store = ReservationStore.from_file()
        led = Ledger(store, nthreads=4)
        bills = led.bills()
        dt = time.perf_counter() - t0
        times.append(dt)
        led.close()
        del store, led, bills
    return times


def main() -> int:
    RESULTS_DIR.mkdir(exist_ok=True)
    if not RESERVATIONS_PATH.exists():
        print("missing reservations; run: make data")
        return 2

    pin = pin_four_cores()
    print(f"[bench] affinity={pin}; edit_steps={EDIT_STEPS}; cold_rounds={COLD_ROUNDS}")

    cold_times = cold_open_seconds(COLD_ROUNDS)
    cold_med = statistics.median(cold_times)
    print(f"[bench] cold open: {[round(t*1e3,1) for t in cold_times]} ms "
          f"median={cold_med*1e3:.1f} ms (gate < {COLD_GATE_S*1e3:.0f} ms)")

    # ---- Edit latency: confirm one reservation, refresh its student's bill --
    store = ReservationStore.from_file()
    led = Ledger(store, nthreads=4)
    n = store.n
    rng = np.random.default_rng(20261210)
    edit_records = rng.integers(0, n, size=EDIT_STEPS)
    # Deterministic replacement interval for each edit (kept in track bounds).
    new_starts = rng.integers(0, 16_000_000 - 4096, size=EDIT_STEPS)
    new_lens = rng.integers(17, 4097, size=EDIT_STEPS)

    lat_ms: list[float] = []
    verify_bad = 0
    cols = store.cols
    for k in range(EDIT_STEPS):
        i = int(edit_records[k])
        s = int(new_starts[k])
        e = s + int(new_lens[k])
        t0 = time.perf_counter_ns()
        bill = led.confirm(i, s, e)
        dt_ms = (time.perf_counter_ns() - t0) / 1e6
        lat_ms.append(dt_ms)
        if k < 200:
            # The returned bill must describe this reservation's own (student,bench).
            if (bill.student, bill.bench) != (int(cols["student"][i]), int(cols["bench"][i])):
                verify_bad += 1

    p50 = percentile(lat_ms, 50)
    p95 = percentile(lat_ms, 95)
    p99 = percentile(lat_ms, 99)
    mx = max(lat_ms)
    print(f"[bench] edit latency (in-process): P50={p50:.3f} ms P95={p95:.3f} ms "
          f"P99={p99:.3f} ms max={mx:.3f} ms (gate P95 < {EDIT_P95_GATE_MS:.0f} ms)")

    # ---- Same edit seen through the real HTTP server ---------------------
    http_rep = measure_http_edits(edit_records, new_starts, new_lens)
    http_ok = http_rep is not None and http_rep["p95_ms"] < EDIT_P95_GATE_MS

    rss = extra_rss_mib()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(f"[bench] memory: VmRSS={rss:.1f} MiB peak={peak:.1f} MiB "
          f"(gate extra < {EXTRA_RSS_GATE_MIB:.0f} MiB)")

    ok = (cold_med < COLD_GATE_S and p95 < EDIT_P95_GATE_MS and http_ok
          and verify_bad == 0 and peak < EXTRA_RSS_GATE_MIB)
    report = {
        "status": "PASS" if ok else "FAIL",
        "affinity": pin,
        "n_reservations": n,
        "n_bills": led.n_bills,
        "cold_open": {
            "rounds_ms": [t * 1e3 for t in cold_times],
            "median_ms": cold_med * 1e3,
            "gate_ms": COLD_GATE_S * 1e3,
            "pass": cold_med < COLD_GATE_S,
        },
        "edit_latency": {
            "steps": EDIT_STEPS,
            "p50_ms": p50,
            "p95_ms": p95,
            "p99_ms": p99,
            "max_ms": mx,
            "gate_p95_ms": EDIT_P95_GATE_MS,
            "pass": p95 < EDIT_P95_GATE_MS,
            "bill_identity_errors": verify_bad,
        },
        "http_edit_to_student_view": http_rep,
        "memory": {
            "vm_rss_mib": rss,
            "process_peak_mib": peak,
            "gate_extra_mib": EXTRA_RSS_GATE_MIB,
            "pass": peak < EXTRA_RSS_GATE_MIB,
        },
    }
    (RESULTS_DIR / "settlement_bench.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    led.close()
    print(f"[bench] wrote {RESULTS_DIR/'settlement_bench.json'} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
