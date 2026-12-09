#!/usr/bin/env python3
"""Generate the deterministic lab-bench reservation dataset.

Outputs:
  data/reservations.bin           structure-of-arrays store (see settlement.h)
  data/reservations_manifest.json roster, per-bill expected union durations
                                  and tagged shape cases

Store layout (structure-of-arrays, little-endian, 40 B/reservation):
  int32 student[n] | int32 bench[n] |
  int64 submitted_start[n] | int64 submitted_end[n] |
  int64 actual_start[n] | int64 actual_end[n]

There are exactly 100 bills = 100 distinct (student, bench) pairs, spread as
10 students x 10 benches so every student spans all benches.  The 1,000,000
reservations concentrate on these pairs, making overlapping reservations of
one student on one bench the common case.

Shapes the settlement path must cover:
  * heavy overlap within a (student, bench) pair -> charged once by union;
  * empty reservations (actual_end <= actual_start), never billed;
  * the same student owning rows on many benches -> one bill per bench.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pressure_rmq.settlement import STORE_FIELDS, STORE_DTYPES, RECORD_BYTES  # noqa: E402

DATA_DIR = ROOT / "data"
N_RESERVATIONS = 1_000_000
SEED = 20261209
TRACK_N = 16_000_000

N_STUDENTS = 10
N_BENCHES = 10
N_BILLS = N_STUDENTS * N_BENCHES  # 100 distinct (student, bench) pairs
PAIR_SPAN = TRACK_N // N_BILLS     # cluster each pair inside its own span
EMPTY_FRACTION = 0.06


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_reservations(seed: int = SEED) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = N_RESERVATIONS

    pair_id = rng.integers(0, N_BILLS, size=n, dtype=np.int64)
    pair_id[:N_BILLS] = np.arange(N_BILLS)  # every pair gets rows

    student = (pair_id % N_STUDENTS).astype(np.int32)
    bench = (pair_id // N_STUDENTS).astype(np.int32)

    # Confirmed loaded interval clustered to the pair's span, so rows of one
    # (student, bench) heavily overlap each other.
    span_lo = pair_id * PAIR_SPAN
    jitter = rng.integers(0, PAIR_SPAN - 8192, size=n, dtype=np.int64)
    actual_start = span_lo + jitter
    actual_len = rng.integers(17, 4097, size=n, dtype=np.int64)
    actual_end = np.minimum(actual_start + actual_len, TRACK_N)

    # Empty reservations collapse to zero width (never billed).
    empty = rng.random(n) < EMPTY_FRACTION
    actual_end[empty] = actual_start[empty]

    # Submitted request: a wider requested window around the loaded span.
    sub_pad_l = rng.integers(0, 4097, size=n, dtype=np.int64)
    sub_pad_r = rng.integers(0, 4097, size=n, dtype=np.int64)
    sub_start = np.maximum(0, actual_start - sub_pad_l)
    sub_end = np.maximum(sub_start + 1, np.minimum(TRACK_N, actual_end + sub_pad_r))

    order = rng.permutation(n)
    return {
        "student": student[order],
        "bench": bench[order],
        "submitted_start": sub_start[order],
        "submitted_end": sub_end[order],
        "actual_start": actual_start[order],
        "actual_end": actual_end[order],
    }


def expected_bills(cols: dict[str, np.ndarray]) -> list[dict]:
    """Per-(student,bench) union durations via numpy lexsort + linear scan."""
    st = cols["student"].astype(np.int64)
    bn = cols["bench"].astype(np.int64)
    a0 = cols["actual_start"].astype(np.int64)
    a1 = cols["actual_end"].astype(np.int64)
    key = st * (1 << 21) + bn
    order = np.lexsort((a0, key))
    ks = key[order]
    a0s = a0[order]
    a1s = a1[order]
    n = int(st.shape[0])
    change = np.nonzero(np.diff(ks) != 0)[0] + 1
    lo = np.concatenate(([0], change))
    hi = np.concatenate((change, [n]))

    bills: list[dict] = []
    for gi in range(lo.shape[0]):
        s0 = lo[gi]
        s1 = hi[gi]
        dur = 0
        cur_s = cur_e = 0
        have = False
        n_empty = 0
        n_charged = 0
        for j in range(s0, s1):
            s = int(a0s[j]); e = int(a1s[j])
            if e <= s:
                n_empty += 1
                continue
            n_charged += 1
            if not have:
                cur_s, cur_e, have = s, e, True
            elif s > cur_e:
                dur += cur_e - cur_s
                cur_s, cur_e = s, e
            elif e > cur_e:
                cur_e = e
        if have:
            dur += cur_e - cur_s
        first = int(order[s0])
        bills.append({
            "student": int(st[first]),
            "bench": int(bn[first]),
            "duration": int(dur),
            "n_reservations": int(s1 - s0),
            "n_empty": int(n_empty),
            "n_charged": int(n_charged),
        })
    return bills


def write_store(path: Path, cols: dict[str, np.ndarray]) -> None:
    with path.open("wb") as f:
        for name in STORE_FIELDS:
            np.ascontiguousarray(cols[name], dtype=STORE_DTYPES[name]).tofile(f)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATA_DIR / "reservations.bin"
    manifest_path = DATA_DIR / "reservations_manifest.json"
    if out_path.exists() and manifest_path.exists() and not args.force:
        print(f"[generate_reservations] exists: {out_path} (use --force)")
        return 0

    print(f"[generate_reservations] synthesizing {N_RESERVATIONS:,} reservations "
          f"over {N_BILLS} bills (seed={args.seed}) ...")
    cols = build_reservations(args.seed)
    n = int(cols["student"].shape[0])
    if n != N_RESERVATIONS:
        raise RuntimeError(f"unexpected row count {n}")
    if int(cols["actual_start"].max()) >= (1 << 25):
        raise RuntimeError("actual_start exceeds C key budget")
    if int(cols["student"].max()) >= (1 << 21) or int(cols["bench"].max()) >= (1 << 13):
        raise RuntimeError("student/bench id exceeds C key budget")

    write_store(out_path, cols)
    digest = sha256_file(out_path)

    bills = expected_bills(cols)
    if len(bills) != N_BILLS:
        raise RuntimeError(f"expected {N_BILLS} bills, got {len(bills)}")
    n_empty_rows = int(np.count_nonzero(cols["actual_end"] <= cols["actual_start"]))
    manifest = {
        "name": "lab-bench-reservations-1m",
        "n_reservations": n,
        "record_bytes": RECORD_BYTES,
        "layout": "soa",
        "fields": list(STORE_FIELDS),
        "seed": args.seed,
        "track_n_samples": TRACK_N,
        "n_students": N_STUDENTS,
        "n_benches": N_BENCHES,
        "n_bills_expected": len(bills),
        "n_empty_reservations": n_empty_rows,
        "expected_bills": bills,
        "sha256": digest,
        "file_bytes": out_path.stat().st_size,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    total_dur = sum(b["duration"] for b in bills)
    total_charged = sum(b["n_charged"] for b in bills)
    print(f"[generate_reservations] wrote {out_path} ({out_path.stat().st_size:,} B) "
          f"sha256={digest[:16]}…")
    print(f"[generate_reservations] bills={len(bills)} empty_rows={n_empty_rows} "
          f"charged_rows={total_charged} total_union_samples={total_dur:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
