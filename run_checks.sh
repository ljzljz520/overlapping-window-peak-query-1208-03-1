#!/usr/bin/env bash
# Full acceptance pipeline for the pressure-waveform selector + settlement.
# Runs: C builds -> data/query/reservation generation -> unit tests
#       -> 400k RMQ correctness -> settlement billing correctness
#       -> 6x benchmark -> settlement perf gates -> drag P95 latency -> RSS.
# All metrics are written to results/*.json and printed to stdout.
set -euo pipefail

cd "$(dirname "$0")"

echo "==> [1/9] building C RMQ engine + CLI + settlement ledger"
make engine cli settle_lib

echo "==> [2/9] generating 16M track, 400k queries, 1M-reservation ledger (if absent)"
make data queries reservations

echo "==> [3/9] unit differential tests (RMQ + settlement)"
make test

echo "==> [4/9] full 400k RMQ correctness vs per-segment NumPy + special coverage"
python3 tools/verify.py

echo "==> [5/9] settlement bills vs manifest AND manual per-sample oracle"
python3 tools/verify_settlement.py

echo "==> [6/9] single-core RMQ speed benchmark (gate: median speedup >= 6x)"
python3 tools/benchmark.py

echo "==> [7/9] settlement perf (gates: cold open < 1.5s, edit P95 < 40ms, RSS < 180MiB)"
python3 tools/settlement_bench.py

echo "==> [8/9] drag-to-marker P95 latency (gate: P95 < 60 ms, incl. HTTP)"
python3 tools/drag_latency.py --with-server --steps 3000

echo "==> [9/9] RMQ engine RSS footprint (gate: engine extra < 160 MiB)"
python3 tools/rss_check.py

echo
echo "ALL ACCEPTANCE CHECKS COMPLETE. Reports in results/"
ls -1 results/*.json 2>/dev/null || true
