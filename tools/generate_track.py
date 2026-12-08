#!/usr/bin/env python3
"""Generate the replayable 16,000,000-point pressure waveform track.

Outputs:
  data/pressure_f32.bin         raw little-endian float32 samples (64 MiB)
  data/track_manifest.json      seed, sha256 and planted feature locations

The synthesis is fully deterministic (fixed NumPy PCG64 seed plus explicit
feature placement).  Planted features that the workload must cover:

  * plateau segments whose every sample is the SAME float32 value
    ("整段等高"), widths 17..4096;
  * pairs of isolated spikes whose two peaks carry the identical float32
    bit pattern ("两个同高尖峰"), separations 24..3600;
  * verified all-negative windows ("覆盖负值").

The raw track is the single source of truth; every query result is checked
against per-interval NumPy traversal of this file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

N_SAMPLES = 16_000_000
SEED = 20261208

N_PLATEAUS = 64
N_SPIKE_PAIRS = 160
N_NEGATIVE_ZONES = 40
N_RANDOM_PULSES = 900

PLATEAU_WIDTHS = [
    17, 18, 31, 32, 33, 63, 64, 65, 127, 128, 129,
    255, 256, 257, 511, 512, 513, 1023, 1024, 1025,
    2047, 2048, 2049, 4095, 4096,
]
PLATEAU_VALUES = [
    -88.25, -47.5, -12.0, -3.125, 0.0, 0.0, 7.5, 23.0,
    41.25, 64.0, 91.5, 120.0, -64.0, 15.625,
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _free_interval(reserved: np.ndarray, lo: int, hi: int) -> bool:
    if lo < 0 or hi > N_SAMPLES:
        return False
    return not bool(reserved[lo:hi].any())


def _reserve(reserved: np.ndarray, lo: int, hi: int) -> None:
    reserved[max(0, lo):min(N_SAMPLES, hi)] = True


def build_track(seed: int) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    t = np.arange(N_SAMPLES, dtype=np.float64)

    slow = 52.0 * np.sin(2.0 * np.pi * t / 98304.0 + 0.7)
    pump = 16.0 * np.sin(2.0 * np.pi * t / 4096.0 + 1.3)
    beat = 6.0 * np.sin(2.0 * np.pi * t / 512.0 + 2.1)
    envelope = 1.0 + 0.22 * np.sin(2.0 * np.pi * t / 24576.0 + 0.4)
    noise = rng.normal(0.0, 1.1, size=N_SAMPLES)
    x = ((slow + pump + beat) * envelope + noise).astype(np.float32)

    reserved = np.zeros(N_SAMPLES, dtype=bool)
    plateaus: list[dict] = []
    spike_pairs: list[dict] = []
    occupied: list[tuple[int, int]] = []

    def overlaps_occupied(lo: int, hi: int, gap: int = 0) -> bool:
        for o_lo, o_hi in occupied:
            if lo < o_hi + gap and hi > o_lo - gap:
                return True
        return False

    # ---- Constant plateaus -------------------------------------------------
    widths = list(PLATEAU_WIDTHS)
    extra = rng.integers(17, 4097, size=N_PLATEAUS - len(widths)).tolist()
    widths.extend(int(w) for w in extra)
    rng.shuffle(widths)

    slot = (N_SAMPLES - 400_000) // N_PLATEAUS
    for i, width in enumerate(widths[:N_PLATEAUS]):
        width = int(width)
        value = np.float32(PLATEAU_VALUES[i % len(PLATEAU_VALUES)])
        center_hint = 200_000 + i * slot + int(rng.integers(-3000, 3001))
        start = center_hint
        for _ in range(200):
            lo = max(0, start - 128)
            hi = min(N_SAMPLES, start + width + 128)
            if start + width <= N_SAMPLES - 20_000 and not overlaps_occupied(lo, hi, gap=256):
                break
            start += 5000
        else:
            raise RuntimeError(f"could not place plateau {i}")
        end = start + width
        x[start:end] = value
        _reserve(reserved, start - 128, end + 128)
        occupied.append((start - 128, end + 128))
        plateaus.append({
            "start": int(start),
            "end": int(end),
            "width": width,
            "value": float(value),
            "value_bits": int(value.view(np.uint32)),
            "kind": "constant_plateau",
        })

    # ---- Equal-height spike pairs -----------------------------------------
    pair_slot = (N_SAMPLES - 200_000) // N_SPIKE_PAIRS
    for i in range(N_SPIKE_PAIRS):
        sep = int(rng.integers(24, 3601))
        peak_value = np.float32(180.0 + (i % 50) * 4.0)
        hint = 80_000 + i * pair_slot + int(rng.integers(-4000, 4001))
        p1 = hint
        for _ in range(300):
            p2 = p1 + sep
            lo = min(p1, p2) - 96
            hi = max(p1, p2) + 96
            if p2 + 96 < N_SAMPLES - 20_000 and not overlaps_occupied(lo, hi, gap=512):
                break
            p1 += 3000
        else:
            raise RuntimeError(f"could not place spike pair {i}")
        p2 = p1 + sep

        # Deterministic sharp spike shape; both peaks share identical bits.
        for p in (p1, p2):
            x[p - 1] = peak_value - np.float32(2.0)
            x[p + 1] = peak_value - np.float32(2.0)
            x[p] = peak_value
        _reserve(reserved, p1 - 96, p1 + 96)
        _reserve(reserved, p2 - 96, p2 + 96)
        occupied.append((p1 - 96, p1 + 96))
        occupied.append((p2 - 96, p2 + 96))
        spike_pairs.append({
            "p1": int(p1),
            "p2": int(p2),
            "separation": int(sep),
            "value": float(peak_value),
            "value_bits": int(peak_value.view(np.uint32)),
            "kind": "equal_spike_pair",
        })

    # ---- Random single-sample pressure transients (avoid planted zones) ---
    candidates = rng.integers(0, N_SAMPLES, size=N_RANDOM_PULSES * 12)
    placed = 0
    for pos in candidates:
        if placed >= N_RANDOM_PULSES:
            break
        pos = int(pos)
        if reserved[pos] or reserved[max(0, pos - 4):pos + 5].any():
            continue
        amp = np.float32(rng.uniform(25.0, 90.0))
        x[pos] = x[pos] + amp
        placed += 1

    # ---- Verified all-negative windows ------------------------------------
    # Deep troughs of the slow component are safely negative even after the
    # faster components and noise.  Verify against the actual samples and
    # shrink the window until every sample is strictly below zero.
    negative_zones: list[dict] = []
    phase_offset = 0.7
    for k in range(N_NEGATIVE_ZONES * 2):
        phase = 1.5 * np.pi + 2.0 * np.pi * k
        center = int(round((phase - phase_offset) * 98304.0 / (2.0 * np.pi)))
        if not (20_000 < center < N_SAMPLES - 20_000):
            continue
        half = 2048
        z0, z1 = center - half, center + half
        while z1 - z0 > 256 and not bool(np.all(x[z0:z1] < 0.0)):
            half //= 2
            z0, z1 = center - half, center + half
        if bool(np.all(x[z0:z1] < 0.0)) and z1 - z0 >= 256:
            negative_zones.append({
                "start": int(z0),
                "end": int(z1),
                "width": int(z1 - z0),
                "min_value": float(x[z0:z1].min()),
                "max_value": float(x[z0:z1].max()),
                "kind": "negative_window",
            })
        if len(negative_zones) >= N_NEGATIVE_ZONES:
            break

    manifest = {
        "name": "pressure-waveform-16m",
        "n_samples": N_SAMPLES,
        "dtype": "float32",
        "bytes_per_sample": 4,
        "seed": seed,
        "generator": "tools/generate_track.py",
        "track_file": "data/pressure_f32.bin",
        "n_plateaus": len(plateaus),
        "n_spike_pairs": len(spike_pairs),
        "n_negative_zones": len(negative_zones),
        "plateaus": plateaus,
        "spike_pairs": spike_pairs,
        "negative_zones": negative_zones,
    }
    return np.ascontiguousarray(x, dtype=np.float32), manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="regenerate even if files exist")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATA_DIR / "pressure_f32.bin"
    manifest_path = DATA_DIR / "track_manifest.json"

    if out_path.exists() and manifest_path.exists() and not args.force:
        print(f"[generate_track] exists: {out_path} (use --force to regenerate)")
        return 0

    print(f"[generate_track] synthesizing {N_SAMPLES:,} float32 samples (seed={args.seed}) ...")
    track, manifest = build_track(args.seed)
    if track.size != N_SAMPLES:
        raise RuntimeError(f"unexpected track size {track.size}")

    track.tofile(out_path)
    digest = sha256_file(out_path)
    manifest["sha256"] = digest
    manifest["file_bytes"] = out_path.stat().st_size
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    print(f"[generate_track] wrote {out_path} ({out_path.stat().st_size:,} bytes)")
    print(f"[generate_track] sha256={digest}")
    print(f"[generate_track] plateaus={manifest['n_plateaus']} "
          f"spike_pairs={manifest['n_spike_pairs']} "
          f"negative_zones={manifest['n_negative_zones']}")
    print(f"[generate_track] range=[{float(track.min()):.3f}, {float(track.max()):.3f}] "
          f"mean={float(track.mean()):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
