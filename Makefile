# Pressure waveform overlapping-selection RMQ query器 + lab-bench settlement
# Single-core C block sparse-table engine, NumPy oracle/benchmark, web viewer,
# and the C lab-bench occupancy settlement ledger behind the billing page.

CC ?= gcc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra
BUILD := build
LIB := $(BUILD)/librmq.so
CLI := $(BUILD)/rmq_cli
SETTLE_LIB := $(BUILD)/libsettlement.so

PY ?= python3
PIP_REQ := requirements.txt

DATA_TRACK := data/pressure_f32.bin
DATA_QUERIES := data/queries.bin
DATA_RESERVATIONS := data/reservations.bin

.PHONY: all engine cli lib data queries reservations test verify bench latency rss \
        settle_lib settle_verify settle_bench serve check clean help

all: engine cli settle_lib

help:
	@echo "Targets:"
	@echo "  make engine         build the C RMQ shared library (build/librmq.so)"
	@echo "  make cli            build the C batch CLI (build/rmq_cli)"
	@echo "  make settle_lib     build the C settlement ledger (build/libsettlement.so)"
	@echo "  make data           generate the 16M-point track (if missing)"
	@echo "  make queries        generate the 400k query workload (if missing)"
	@echo "  make reservations   generate the 1M-reservation / 100-bill dataset"
	@echo "  make test           run unittest differential tests (RMQ + settlement)"
	@echo "  make verify         full 400k correctness vs per-segment NumPy + coverage + RSS"
	@echo "  make settle_verify  bills vs manifest AND manual per-sample oracle"
	@echo "  make bench          6x speed benchmark (single core, median of 5 rounds)"
	@echo "  make settle_bench   cold open < 1.5s, edit P95 < 40ms, RSS < 180MiB"
	@echo "  make latency        drag P95 probe (in-process + spawned HTTP server)"
	@echo "  make rss            dedicated engine RSS check (< 160 MiB extra)"
	@echo "  make serve          start viewer: query + settlement at http://127.0.0.1:8765"
	@echo "  make check          everything above except serve (full acceptance pipeline)"
	@echo "  make clean          remove build artifacts"

$(BUILD):
	mkdir -p $(BUILD)

$(LIB): src/rmq_engine.c src/rmq_engine.h | $(BUILD)
	$(CC) $(CFLAGS) -fPIC -shared src/rmq_engine.c -o $@

$(CLI): src/rmq_engine.c src/rmq_engine.h | $(BUILD)
	$(CC) $(CFLAGS) -DRMQ_CLI src/rmq_engine.c -o $@

$(SETTLE_LIB): src/settlement.c src/settlement.h | $(BUILD)
	$(CC) $(CFLAGS) -fPIC -shared src/settlement.c -o $@ -lpthread

engine: $(LIB)
cli: $(CLI)
settle_lib: $(SETTLE_LIB)

data:
	$(PY) tools/generate_track.py

queries: data
	$(PY) tools/generate_queries.py

reservations: data
	$(PY) tools/generate_reservations.py

test: engine settle_lib
	$(PY) -m unittest discover -s tests -v

verify: engine queries
	$(PY) tools/verify.py

settle_verify: settle_lib reservations
	$(PY) tools/verify_settlement.py

bench: engine queries
	$(PY) tools/benchmark.py

settle_bench: settle_lib reservations
	$(PY) tools/settlement_bench.py

latency: engine queries
	$(PY) tools/drag_latency.py --with-server --steps 3000

rss: engine
	$(PY) tools/rss_check.py

serve: engine settle_lib data reservations
	$(PY) viewer/server.py --host 127.0.0.1 --port 8765

check: engine cli settle_lib data queries reservations test verify settle_verify \
       bench settle_bench latency rss
	@echo ""
	@echo "===================== ALL CHECKS PASSED ====================="
	@echo " reports: results/verify_report.json results/benchmark.json"
	@echo "          results/settlement_verify_report.json results/settlement_bench.json"
	@echo "          results/latency_report.json results/rss_report.json"
	@echo " viewer:  make serve  ->  http://127.0.0.1:8765  (/ and /settlement.html)"

clean:
	rm -rf $(BUILD)
