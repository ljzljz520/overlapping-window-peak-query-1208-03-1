#!/usr/bin/env python3
"""Drag-to-peak-marker latency probe.

Simulates a deterministic sequence of drag gestures over the track and
measures the time from issuing a query to having the correct result (the same
call the viewer makes on every pointer move).  Two measurement paths:

  default              in-process RMQEngine.query() (ctypes -> C kernel)
  --with-server       spawn viewer/server.py and drive POST /api/query over
                      localhost HTTP with urllib (full server + JSON stack)
  --http URL          probe an already running viewer server

The acceptance gate is P95 < 60 ms (we expect single-digit milliseconds).
Also cross-checks every returned index against the in-process engine and,
for a deterministic subset, against a direct NumPy traversal.

Writes results/latency_report.json.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pressure_rmq import RMQEngine  # noqa: E402
from pressure_rmq.engine import TRACK_PATH  # noqa: E402

RESULTS_DIR = ROOT / "results"
GATE_P95_MS = 60.0


def percentile(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = min(len(xs) - 1, int(np.ceil(p / 100.0 * len(xs))) - 1)
    return xs[k]


def build_drag_trajectory(n: int, manifest: dict, steps: int, seed: int) -> list[tuple[int, int, str]]:
    """Deterministic drag steps: random-walk intervals + feature snaps."""
    rng = np.random.default_rng(seed)
    out: list[tuple[int, int, str]] = []

    # Start from a mid track location with a moderate window.
    l = int(rng.integers(0, n - 4096))
    w = int(rng.integers(17, 4097))
    r = l + w
    for i in range(steps):
        mode = i % 10
        if mode == 0 and manifest.get("spike_pairs"):
            sp = manifest["spike_pairs"][int(rng.integers(0, len(manifest["spike_pairs"])))]
            l = int(sp["p1"] - int(rng.integers(8, 128)))
            r = int(sp["p2"] + int(rng.integers(8, 128)))
            if r - l > 4096:
                r = l + 4096
            tag = "spike_pair"
        elif mode == 1 and manifest.get("plateaus"):
            p = manifest["plateaus"][int(rng.integers(0, len(manifest["plateaus"])))]
            pw = min(p["width"], 4096)
            l = p["start"] + int(rng.integers(0, max(1, p["width"] - pw + 1)))
            r = l + pw
            tag = "plateau"
        elif mode == 2 and manifest.get("negative_zones"):
            z = manifest["negative_zones"][int(rng.integers(0, len(manifest["negative_zones"])))]
            ww = int(rng.integers(17, min(1024, z["width"]) + 1))
            l = int(rng.integers(z["start"], max(z["start"] + 1, z["end"] - ww + 1)))
            r = l + ww
            tag = "negative"
        else:
            # Random-walk the two endpoints like pointer movement.
            dl = int(rng.integers(-220, 221))
            dr = int(rng.integers(-220, 221))
            l = max(0, min(n - 17, l + dl))
            r = max(l + 17, min(n, r + dr))
            width = r - l
            if width > 4096:  # keep the contractual width band for most steps
                if r - l > 8192 or i % 3 == 0:
                    r = l + 4096
                else:
                    c = (l + r) // 2
                    l = max(0, c - 2048)
                    r = min(n, l + 4096)
                    l = max(0, r - 4096)
            if width < 17:
                r = min(n, l + 17)
            tag = "drag_walk"
        out.append((int(l), int(r), tag))
    return out


def time_inprocess(engine: RMQEngine, traj: list[tuple[int, int, str]]) -> dict:
    lat_ms: list[float] = []
    checked = 0
    for l, r, _tag in traj:
        t0 = time.perf_counter_ns()
        value, index = engine.query(l, r)
        dt_ms = (time.perf_counter_ns() - t0) / 1e6
        lat_ms.append(dt_ms)
        if checked < 200:  # spot-check against direct NumPy traversal
            seg = engine.data[l:r]
            assert index == l + int(seg.argmax()), (l, r, index)
            assert value == float(seg.max()), (l, r, value)
            checked += 1
    return summarize(lat_ms, "inprocess")


def time_http(url: str, traj: list[tuple[int, int, str]],
              local_engine: RMQEngine | None) -> dict:
    lat_ms: list[float] = []
    mismatches = 0
    for l, r, _tag in traj:
        body = json.dumps({"l": l, "r": r}).encode()
        req = urllib.request.Request(
            url.rstrip("/") + "/api/query", data=body,
            headers={"Content-Type": "application/json"}, method="POST")
        t0 = time.perf_counter_ns()
        with urllib.request.urlopen(req, timeout=10) as resp:
            d = json.loads(resp.read())
        dt_ms = (time.perf_counter_ns() - t0) / 1e6
        lat_ms.append(dt_ms)
        if local_engine is not None:
            lv, li = local_engine.query(l, r)
            if d["index"] != li or abs(d["value"] - lv) > 0.0 or \
                    np.float32(d["value"]).view(np.uint32) != np.float32(lv).view(np.uint32):
                mismatches += 1
    report = summarize(lat_ms, "http")
    report["response_mismatches_vs_local"] = mismatches
    return report


def summarize(lat_ms: list[float], path: str) -> dict:
    return {
        "path": path,
        "steps": len(lat_ms),
        "p50_ms": percentile(lat_ms, 50),
        "p95_ms": percentile(lat_ms, 95),
        "p99_ms": percentile(lat_ms, 99),
        "max_ms": max(lat_ms),
        "mean_ms": float(np.mean(lat_ms)),
        "gate_p95_ms": GATE_P95_MS,
        "pass": percentile(lat_ms, 95) < GATE_P95_MS,
    }


def free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def wait_ready(url: str, timeout_s: float = 15.0) -> None:
    deadline = time.time() + timeout_s
    last = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url + "/api/meta", timeout=1) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:  # server still starting
            last = exc
            time.sleep(0.1)
    raise RuntimeError(f"server did not become ready: {last}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=424242)
    ap.add_argument("--http", default=None, help="probe a running server URL")
    ap.add_argument("--with-server", action="store_true",
                     help="spawn viewer/server.py and probe it over HTTP")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    try:
        os.sched_setaffinity(0, {0})
    except (OSError, AttributeError):
        pass

    manifest_path = ROOT / "data" / "track_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    traj = build_drag_trajectory(16_000_000, manifest, args.steps, args.seed)

    a = np.fromfile(TRACK_PATH, dtype=np.float32)
    engine = RMQEngine(a)

    reports = [time_inprocess(engine, traj)]
    print(f"[latency] in-process  steps={args.steps} "
          f"P50={reports[0]['p50_ms']:.3f} ms  P95={reports[0]['p95_ms']:.3f} ms  "
          f"P99={reports[0]['p99_ms']:.3f} ms  max={reports[0]['max_ms']:.3f} ms")

    server_proc = None
    try:
        if args.with_server:
            port = free_port()
            log = open(RESULTS_DIR / "viewer_server.log", "wb")
            server_proc = subprocess.Popen(
                [sys.executable, str(ROOT / "viewer" / "server.py"),
                 "--host", "127.0.0.1", "--port", str(port)],
                cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
            url = f"http://127.0.0.1:{port}"
            wait_ready(url)
            print(f"[latency] server ready at {url}")
            rep = time_http(url, traj, engine)
            reports.append(rep)
            print(f"[latency] HTTP loop   steps={args.steps} "
                  f"P50={rep['p50_ms']:.3f} ms  P95={rep['p95_ms']:.3f} ms  "
                  f"P99={rep['p99_ms']:.3f} ms  max={rep['max_ms']:.3f} ms  "
                  f"mismatches={rep['response_mismatches_vs_local']}")
        elif args.http:
            rep = time_http(args.http, traj, engine)
            reports.append(rep)
            print(f"[latency] HTTP {args.http} steps={args.steps} "
                  f"P95={rep['p95_ms']:.3f} ms  mismatches={rep['response_mismatches_vs_local']}")
    finally:
        if server_proc is not None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server_proc.kill()
                server_proc.wait()
        engine.close()

    gate_ok = all(r["pass"] for r in reports)
    out = {"gate_p95_ms": GATE_P95_MS, "pass": gate_ok, "reports": reports,
           "trajectory_seed": args.seed, "steps": args.steps}
    (RESULTS_DIR / "latency_report.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(f"[latency] GATE P95<{GATE_P95_MS:.0f}ms -> {'PASS' if gate_ok else 'FAIL'} "
          f"(wrote results/latency_report.json)")
    return 0 if gate_ok else 1


if __name__ == "__main__":
    sys.exit(main())
