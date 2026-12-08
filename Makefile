# Pressure waveform overlapping-selection RMQ query器
# Single-core C block sparse-table engine + NumPy oracle/benchmark + web viewer.

CC ?= gcc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra
BUILD := build
LIB := $(BUILD)/librmq.so
CLI := $(BUILD)/rmq_cli

PY ?= python3
PIP_REQ := requirements.txt

DATA_TRACK := data/pressure_f32.bin
DATA_QUERIES := data/queries.bin

.PHONY: all engine cli lib data queries test verify bench latency rss serve check clean help

all: engine cli

help:
	@echo "Targets:"
	@echo "  make engine    build the C shared library (build/librmq.so)"
	@echo "  make cli       build the C batch CLI (build/rmq_cli)"
	@echo "  make data      generate the 16M-point replayable track (if missing)"
	@echo "  make queries   generate the 400k query workload (if missing)"
	@echo "  make test      run unittest differential tests"
	@echo "  make verify    full 400k correctness vs per-segment NumPy + coverage + RSS"
	@echo "  make bench     6x speed benchmark (single core, median of 5 rounds)"
	@echo "  make latency   drag P95 probe (in-process + spawned HTTP server)"
	@echo "  make rss       dedicated engine RSS check (< 160 MiB extra)"
	@echo "  make serve     start the drag viewer at http://127.0.0.1:8765"
	@echo "  make check     everything above except serve (full acceptance pipeline)"
	@echo "  make clean     remove build artifacts"

$(BUILD):
	mkdir -p $(BUILD)

$(LIB): src/rmq_engine.c src/rmq_engine.h | $(BUILD)
	$(CC) $(CFLAGS) -fPIC -shared src/rmq_engine.c -o $@

$(CLI): src/rmq_engine.c src/rmq_engine.h | $(BUILD)
	$(CC) $(CFLAGS) -DRMQ_CLI src/rmq_engine.c -o $@

engine: $(LIB)
cli: $(CLI)

data:
	$(PY) tools/generate_track.py

queries: data
	$(PY) tools/generate_queries.py

test: engine
	$(PY) -m unittest discover -s tests -v

verify: engine queries
	$(PY) tools/verify.py

bench: engine queries
	$(PY) tools/benchmark.py

latency: engine queries
	$(PY) tools/drag_latency.py --with-server --steps 3000

rss: engine
	$(PY) tools/rss_check.py

serve: engine data
	$(PY) viewer/server.py --host 127.0.0.1 --port 8765

check: engine cli data queries test verify bench latency rss
	@echo ""
	@echo "===================== ALL CHECKS PASSED ====================="
	@echo " reports: results/verify_report.json results/benchmark.json"
	@echo "          results/latency_report.json results/rss_report.json"
	@echo " viewer:  make serve  ->  http://127.0.0.1:8765"

clean:
	rm -rf $(BUILD)
