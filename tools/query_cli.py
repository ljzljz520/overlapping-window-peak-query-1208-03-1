#!/usr/bin/env python3
"""Ad-hoc single-interval query from the command line.

Examples:
  python3 tools/query_cli.py 1000 5000
  python3 tools/query_cli.py 0 16000000 --track data/pressure_f32.bin
  python3 tools/query_cli.py --features spike   # jump-info for a planted pair
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pressure_rmq import RMQEngine  # noqa: E402
from pressure_rmq.engine import TRACK_PATH, MANIFEST_PATH  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Query one [l, r) interval on the pressure track")
    ap.add_argument("left", nargs="?", type=int)
    ap.add_argument("right", nargs="?", type=int)
    ap.add_argument("--track", default=str(TRACK_PATH))
    ap.add_argument("--features", choices=["spike", "plateau", "negative"],
                    help="print a planted feature interval instead of querying")
    args = ap.parse_args()

    if args.features:
        man = json.loads(MANIFEST_PATH.read_text())
        if args.features == "spike":
            f = man["spike_pairs"][0]
            print(json.dumps({"kind": "equal_spike_pair", **f}, indent=2))
        elif args.features == "plateau":
            f = max(man["plateaus"], key=lambda p: p["width"])
            print(json.dumps({"kind": "constant_plateau", **f}, indent=2))
        else:
            f = man["negative_zones"][0]
            print(json.dumps({"kind": "negative_window", **f}, indent=2))
        return 0

    if args.left is None or args.right is None:
        ap.error("provide both left and right, or use --features")

    a = np.fromfile(args.track, dtype=np.float32)
    with RMQEngine(a) as eng:
        value, index = eng.query(args.left, args.right)
    print(json.dumps({"l": args.left, "r": args.right, "width": args.right - args.left,
                      "max_value": value, "first_argmax_index": index,
                      "value_at_index": float(a[index])}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
