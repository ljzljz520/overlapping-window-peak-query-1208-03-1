#!/usr/bin/env python3
"""Local web server for the pressure-waveform overlap selection query tool.

Serves the single-page drag viewer (viewer/static/index.html) and a small
JSON API backed by the C RMQ engine:

  GET  /api/meta                        track metadata
  GET  /api/overview?buckets=2048       full-track min/max decimation
  GET  /api/render?l=&r=&buckets=        min/max decimation of a view
  POST /api/query     {"l":int,"r":int}  max value + first argmax index
  GET  /api/features                     planted demo features

Run:  python3 viewer/server.py --host 127.0.0.1 --port 8765
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pressure_rmq import RMQEngine  # noqa: E402
from pressure_rmq.engine import TRACK_PATH, MANIFEST_PATH  # noqa: E402

STATIC_DIR = ROOT / "viewer" / "static"
STATIC_INDEX = STATIC_DIR / "index.html"
STATIC_ASSETS = {
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
}


class ViewerState:
    def __init__(self) -> None:
        self.t0 = time.perf_counter()
        self.data = np.fromfile(TRACK_PATH, dtype=np.float32)
        if self.data.size != 16_000_000:
            raise RuntimeError(f"expected 16,000,000 samples, got {self.data.size}")
        self.engine = RMQEngine(self.data)
        self.manifest = json.loads(MANIFEST_PATH.read_text()) if MANIFEST_PATH.exists() else {}
        self._overview_cache: dict[int, dict] = {}

    def overview(self, buckets: int) -> dict:
        buckets = max(64, min(buckets, 8192))
        cached = self._overview_cache.get(buckets)
        if cached is not None:
            return cached
        mn, mx = self.engine.decimate(0, self.data.size, buckets)
        out = {"buckets": buckets, "min": [float(v) for v in mn],
               "max": [float(v) for v in mx]}
        self._overview_cache[buckets] = out
        return out

    def render(self, l: int, r: int, buckets: int) -> dict:
        n = self.data.size
        l = max(0, min(l, n - 1))
        r = max(l + 1, min(r, n))
        buckets = max(64, min(buckets, 4096))
        mn, mx = self.engine.decimate(l, r, buckets)
        return {"l": l, "r": r, "buckets": buckets,
                "min": [float(v) for v in mn], "max": [float(v) for v in mx]}

    def query(self, l: int, r: int) -> dict:
        value, index = self.engine.query(l, r)
        return {"l": l, "r": r, "width": r - l, "value": value, "index": index}

    def features(self) -> dict:
        m = self.manifest
        return {
            "n_samples": self.data.size,
            "counts": {
                "plateaus": m.get("n_plateaus", 0),
                "spike_pairs": m.get("n_spike_pairs", 0),
                "negative_zones": m.get("n_negative_zones", 0),
            },
            "plateaus": [
                {"start": p["start"], "end": p["end"], "width": p["width"], "value": p["value"]}
                for p in m.get("plateaus", [])[:10]
            ],
            "spike_pairs": [
                {"p1": p["p1"], "p2": p["p2"], "separation": p["separation"], "value": p["value"]}
                for p in m.get("spike_pairs", [])[:10]
            ],
            "negative_zones": [
                {"start": z["start"], "end": z["end"], "width": z["width"],
                 "max_value": z["max_value"]}
                for z in m.get("negative_zones", [])[:10]
            ],
        }


STATE: ViewerState | None = None


class Handler(BaseHTTPRequestHandler):
    server_version = "pressure-rmq-viewer/1.0"

    def log_message(self, fmt: str, *args) -> None:  # quiet by default
        if "--verbose-http" in sys.argv:
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _send_json(self, obj: dict, status: int = 200) -> None:
        body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self) -> None:
        body = STATIC_INDEX.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_static(self, name: str, ctype: str) -> None:
        path = (STATIC_DIR / name).resolve()
        if STATIC_DIR.resolve() not in path.parents or not path.is_file():
            self._send_json({"error": f"missing asset {name}"}, status=404)
            return
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        assert STATE is not None
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)
        try:
            if path in ("/", "/index.html"):
                self._send_html()
            elif path in STATIC_ASSETS:
                name, ctype = STATIC_ASSETS[path]
                self._send_static(name, ctype)
            elif path == "/api/meta":
                self._send_json({
                    "n": STATE.data.size,
                    "dtype": "float32",
                    "engine_index_mib": round(STATE.engine.index_bytes / 1024 ** 2, 2),
                    "uptime_s": round(time.perf_counter() - STATE.t0, 3),
                })
            elif path == "/api/overview":
                b = int(qs.get("buckets", ["2048"])[0])
                self._send_json(STATE.overview(b))
            elif path == "/api/render":
                l = int(qs["l"][0]); r = int(qs["r"][0]); b = int(qs.get("buckets", ["1024"])[0])
                self._send_json(STATE.render(l, r, b))
            elif path == "/api/features":
                self._send_json(STATE.features())
            else:
                self._send_json({"error": f"unknown path {path}"}, status=404)
        except (ValueError, KeyError) as exc:
            self._send_json({"error": f"bad request: {exc}"}, status=400)
        except Exception as exc:  # pragma: no cover
            self._send_json({"error": f"server error: {exc}"}, status=500)

    def do_POST(self) -> None:  # noqa: N802
        assert STATE is not None
        parsed = urlparse(self.path)
        if parsed.path != "/api/query":
            self._send_json({"error": "unknown path"}, status=404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            req = json.loads(raw.decode("utf-8"))
            l = int(req["l"]); r = int(req["r"])
            n = STATE.data.size
            if not (0 <= l < r <= n):
                self._send_json({"error": f"interval [{l},{r}) out of range n={n}"}, status=400)
                return
            self._send_json(STATE.query(l, r))
        except (KeyError, ValueError, json.JSONDecodeError) as exc:
            self._send_json({"error": f"bad query: {exc}"}, status=400)


def main() -> int:
    ap = argparse.ArgumentParser(description="Pressure waveform drag-query viewer server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    global STATE
    print(f"[server] loading track + building RMQ index ...", flush=True)
    STATE = ViewerState()
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    actual_port = httpd.server_address[1]
    print(f"[server] READY http://{args.host}:{actual_port}  "
          f"(n={STATE.data.size:,}, index={STATE.engine.index_bytes/1024**2:.1f} MiB)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        STATE.engine.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
