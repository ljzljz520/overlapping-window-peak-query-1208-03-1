#!/usr/bin/env bash
# Full acceptance pipeline for the pressure-waveform overlap selector.
# Runs: C build -> data/query generation -> unit tests -> 400k correctness
#       -> 6x benchmark -> drag P95 latency (real HTTP server) -> RSS check.
# All metrics are written to results/*.json and printed to stdout.
set -euo pipefail

cd "$(dirname "$0")"

echo "==> [1/7] building C RMQ engine + CLI"
make engine cli

echo "==> [2/7] generating replayable 16M track + 400k queries (if absent)"
make data queries

echo "==> [3/7] unit differential tests"
make test

echo "==> [4/7] full 400k correctness vs per-segment NumPy + special coverage"
python3 tools/verify.py

echo "==> [5/7] single-core speed benchmark (gate: median speedup >= 6x)"
python3 tools/benchmark.py

echo "==> [6/7] drag-to-marker P95 latency (gate: P95 < 60 ms, incl. HTTP)"
python3 tools/drag_latency.py --with-server --steps 3000

echo "==> [7/7] RSS footprint (gate: engine extra < 160 MiB)"
python3 tools/rss_check.py

echo
echo "ALL ACCEPTANCE CHECKS COMPLETE. Reports in results/"
ls -1 results/*.json 2>/dev/null || true
