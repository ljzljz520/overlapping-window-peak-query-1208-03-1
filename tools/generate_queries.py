#!/usr/bin/env python3
"""Generate the deterministic 400,000-query workload.

Widths are restricted to [17, 4096] samples.  Besides the uniform random
bulk, the workload explicitly injects and tags queries that exercise:

  * negative-only intervals (max value < 0),
  * exact constant plateaus ("整段等高", first max == plateau start),
  * intervals spanning two identical-height spike peaks ("两个同高尖峰",
    first argmax must be the earlier peak),
  * block-boundary / width-edge shapes and track edges.

Outputs:
  data/queries.bin           int32 LE interleaved pairs [l, r) (400k * 8 B)
  data/query_manifest.json   seed, width stats, category counts and the
                             final shuffled indices of every tagged query
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
TRACK_MANIFEST = DATA_DIR / "track_manifest.json"
QUERY_PATH = DATA_DIR / "queries.bin"
QUERY_MANIFEST = DATA_DIR / "query_manifest.json"

N_QUERIES = 400_000
QUERY_SEED = 777001
W_MIN = 17
W_MAX = 4096

BOUNDARY_WIDTHS = [17, 32, 63, 64, 65, 127, 128, 129, 255, 256, 257,
                   511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049,
                   4095, 4096]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--seed", type=int, default=QUERY_SEED)
    args = ap.parse_args()

    if QUERY_PATH.exists() and QUERY_MANIFEST.exists() and not args.force:
        print(f"[generate_queries] exists: {QUERY_PATH} (use --force)")
        return 0

    if not TRACK_MANIFEST.exists():
        raise SystemExit("track manifest missing; run tools/generate_track.py first")
    tman = json.loads(TRACK_MANIFEST.read_text())
    n = int(tman["n_samples"])
    rng = np.random.default_rng(args.seed)

    spec_l: list[int] = []
    spec_r: list[int] = []
    spec_tags: list[dict] = []

    def add(l: int, r: int, category: str, **detail) -> None:
        l, r = int(l), int(r)
        if not (0 <= l < r <= n):
            raise ValueError(f"bad query [{l}, {r}) n={n} cat={category}")
        w = r - l
        if not (W_MIN <= w <= W_MAX):
            raise ValueError(f"width {w} outside [{W_MIN},{W_MAX}] cat={category}")
        spec_l.append(l)
        spec_r.append(r)
        spec_tags.append({"category": category, "l": l, "r": r, "width": w, **detail})

    # ---- Constant plateau queries ----------------------------------------
    for pi, p in enumerate(tman["plateaus"]):
        ps, pe, pw = p["start"], p["end"], p["width"]
        add(ps, pe, "plateau_exact", feature=pi, expected_index=ps, value=p["value"])
        inner_s = ps + (pw - W_MIN) // 2
        add(inner_s, inner_s + W_MIN, "plateau_inner", feature=pi, expected_index=inner_s)
        if pw >= 64:
            add(ps, ps + 64, "plateau_edge", feature=pi, expected_index=ps)
            add(pe - 64, pe, "plateau_edge", feature=pi, expected_index=pe - 64)
        for margin in (8, 64):
            m = min(margin, (W_MAX - pw) // 2)
            if m >= 1:
                add(max(0, ps - m), min(n, pe + m), "plateau_extended",
                    feature=pi, margin=m)

    # ---- Equal-height spike pair queries ----------------------------------
    for si, sp in enumerate(tman["spike_pairs"]):
        p1, p2, sep = sp["p1"], sp["p2"], sp["separation"]
        add(p1, p2 + 1, "spike_both_tight", feature=si, expected_index=p1,
            other_peak=p2, value=sp["value"])
        add(p1 - 8, p2 + 9, "spike_both", feature=si, expected_index=p1,
            other_peak=p2, value=sp["value"], margin=8)
        m64 = min(64, (W_MAX - (sep + 1)) // 2)
        if m64 >= 8:
            add(p1 - m64, p2 + 1 + m64, "spike_both_wide", feature=si,
                expected_index=p1, other_peak=p2, value=sp["value"], margin=m64)
        add(p1 - 32, p1 + 33, "spike_only_first", feature=si, expected_index=p1)
        add(p2 - 32, p2 + 33, "spike_only_second", feature=si, expected_index=p2)

    # ---- Negative-only window queries -------------------------------------
    track = np.memmap(DATA_DIR / "pressure_f32.bin", dtype=np.float32, mode="r", shape=(n,))
    for zi, z in enumerate(tman["negative_zones"]):
        z0, z1, zw = z["start"], z["end"], z["width"]
        center = (z0 + z1) // 2
        for w in (W_MIN, 256, min(1024, zw)):
            if w < W_MIN or w > zw:
                continue
            s = center - w // 2
            s = max(z0, min(s, z1 - w))
            e = s + w
            if bool(np.all(track[s:e] < 0.0)) and float(track[s:e].max()) < 0.0:
                add(s, e, "negative", feature=zi, max_value=float(track[s:e].max()))
    del track

    # ---- Block-boundary / width-shape stress ------------------------------
    n_anchor = 220
    anchors = [int((k + 0.5) * n / n_anchor) & ~(64 - 1) for k in range(n_anchor)]
    for a in anchors:
        for w in BOUNDARY_WIDTHS[::2]:  # 12 widths per anchor
            offset = int(rng.integers(-4, 5))
            l = a + offset
            l = max(0, min(l, n - w))
            add(l, l + w, "block_boundary", anchor=a, width_shape=w)

    # ---- Track-edge queries -----------------------------------------------
    for _ in range(160):
        l = int(rng.integers(0, 4096))
        w = int(rng.integers(W_MIN, W_MAX + 1))
        add(l, l + w, "track_edge_left")
    for _ in range(160):
        r = int(n - rng.integers(0, 4096))
        w = int(rng.integers(W_MIN, W_MAX + 1))
        add(r - w, r, "track_edge_right")

    n_special = len(spec_l)
    n_bulk = N_QUERIES - n_special
    if n_bulk <= 0:
        raise SystemExit(f"special queries {n_special} exceed budget {N_QUERIES}")

    # ---- Uniform random bulk ----------------------------------------------
    bulk_w = rng.integers(W_MIN, W_MAX + 1, size=n_bulk, dtype=np.int64)
    bulk_l = rng.integers(0, n - bulk_w, size=n_bulk, dtype=np.int64)
    bulk_r = bulk_l + bulk_w

    L = np.concatenate([np.asarray(spec_l, dtype=np.int64), bulk_l])
    R = np.concatenate([np.asarray(spec_r, dtype=np.int64), bulk_r])
    if int((R - L).min()) < W_MIN or int((R - L).max()) > W_MAX:
        raise RuntimeError("width invariant violated")
    if int(L.min()) < 0 or int(R.max()) > n:
        raise RuntimeError("range invariant violated")

    # ---- Deterministic shuffle so tagged queries get final positions ------
    order = rng.permutation(N_QUERIES)
    pairs = np.stack([L[order], R[order]], axis=1).astype(np.int32)
    inv = np.empty(N_QUERIES, dtype=np.int64)
    inv[order] = np.arange(N_QUERIES, dtype=np.int64)

    QUERY_PATH.write_bytes(pairs.tobytes())

    special_records = []
    cat_counts: dict[str, int] = {}
    for orig_i, tag in enumerate(spec_tags):
        final_i = int(inv[orig_i])
        cat = tag["category"]
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
        rec = {"index": final_i, **tag}
        special_records.append(rec)

    widths = pairs[:, 1].astype(np.int64) - pairs[:, 0].astype(np.int64)
    manifest = {
        "name": "pressure-rmq-400k-queries",
        "seed": args.seed,
        "n_queries": N_QUERIES,
        "pair_format": "int32 LE interleaved [l, r)",
        "pairs_file": "data/queries.bin",
        "width_min": int(widths.min()),
        "width_max": int(widths.max()),
        "width_mean": float(widths.mean()),
        "width_median": float(np.median(widths)),
        "n_special_injected": n_special,
        "n_bulk_random": n_bulk,
        "category_counts": dict(sorted(cat_counts.items())),
        "special": special_records,
    }
    QUERY_MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    print(f"[generate_queries] wrote {QUERY_PATH} ({QUERY_PATH.stat().st_size:,} bytes)")
    print(f"[generate_queries] Q={N_QUERIES} widths=[{widths.min()},{widths.max()}] "
          f"mean={widths.mean():.1f} median={np.median(widths):.0f}")
    print(f"[generate_queries] special injected={n_special} categories={cat_counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
