"""ctypes binding for the C block sparse-table RMQ engine."""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from pathlib import Path
from typing import Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "rmq_engine.c"
HEADER = ROOT / "src" / "rmq_engine.h"
BUILD_DIR = ROOT / "build"
LIB_PATH = BUILD_DIR / "librmq.so"
CLI_PATH = BUILD_DIR / "rmq_cli"

DATA_DIR = ROOT / "data"
TRACK_PATH = DATA_DIR / "pressure_f32.bin"
QUERY_PATH = DATA_DIR / "queries.bin"
MANIFEST_PATH = DATA_DIR / "track_manifest.json"
QUERY_MANIFEST_PATH = DATA_DIR / "query_manifest.json"

BLOCK_SIZE = 1 << 6


def default_track_path() -> Path:
    return TRACK_PATH


def default_query_path() -> Path:
    return QUERY_PATH


def build_library(verbose: bool = False) -> Path:
    """Compile the shared library if it is missing or older than the source."""
    if LIB_PATH.exists() and SRC.exists() and LIB_PATH.stat().st_mtime >= SRC.stat().st_mtime:
        return LIB_PATH
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        os.environ.get("CC", "gcc"),
        "-O3",
        "-std=c11",
        "-fPIC",
        "-Wall",
        "-Wextra",
        "-shared",
        str(SRC),
        "-o",
        str(LIB_PATH),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"failed to build RMQ library:\n$ {' '.join(cmd)}\n{proc.stderr}"
        )
    if verbose:
        print(f"built {LIB_PATH}")
    return LIB_PATH


def build_cli(verbose: bool = False) -> Path:
    if CLI_PATH.exists() and SRC.exists() and CLI_PATH.stat().st_mtime >= SRC.stat().st_mtime:
        return CLI_PATH
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        os.environ.get("CC", "gcc"),
        "-O3",
        "-std=c11",
        "-Wall",
        "-Wextra",
        "-DRMQ_CLI",
        str(SRC),
        "-o",
        str(CLI_PATH),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"failed to build RMQ CLI:\n{proc.stderr}")
    if verbose:
        print(f"built {CLI_PATH}")
    return CLI_PATH


class _Lib:
    """Lazy, typed ctypes handle to librmq.so."""

    def __init__(self) -> None:
        path = build_library()
        self.lib = ctypes.CDLL(str(path))
        L = self.lib

        L.rmq_build_f32.argtypes = [ctypes.c_void_p, ctypes.c_int64]
        L.rmq_build_f32.restype = ctypes.c_void_p

        L.rmq_build_file_f32.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        L.rmq_build_file_f32.restype = ctypes.c_void_p

        L.rmq_destroy.argtypes = [ctypes.c_void_p]
        L.rmq_destroy.restype = None

        L.rmq_query_first.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
        L.rmq_query_first.restype = ctypes.c_int32

        L.rmq_batch_pairs_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
        ]
        L.rmq_batch_pairs_f32.restype = None

        L.rmq_decimate_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        L.rmq_decimate_f32.restype = None

        L.rmq_index_bytes.argtypes = [ctypes.c_void_p]
        L.rmq_index_bytes.restype = ctypes.c_uint64

        L.rmq_n.argtypes = [ctypes.c_void_p]
        L.rmq_n.restype = ctypes.c_int64

        L.rmq_block_count.argtypes = [ctypes.c_void_p]
        L.rmq_block_count.restype = ctypes.c_int32


_LIB: _Lib | None = None


def _get_lib() -> _Lib:
    global _LIB
    if _LIB is None:
        _LIB = _Lib()
    return _LIB


class RMQEngine:
    """Block sparse-table RMQ over a float32 waveform.

    Parameters
    ----------
    data:
        One-dimensional ``float32`` array.  The engine keeps a reference and
        reads through its pointer with zero copies.  The array must stay
        alive while the engine is used.
    """

    def __init__(self, data: np.ndarray):
        if not isinstance(data, np.ndarray):
            data = np.asarray(data, dtype=np.float32)
        if data.ndim != 1:
            raise ValueError("data must be a 1-D array")
        if data.dtype != np.float32:
            data = np.ascontiguousarray(data, dtype=np.float32)
        else:
            data = np.ascontiguousarray(data)
        self._data = data
        self._n = int(data.shape[0])
        lib = _get_lib().lib
        ptr = data.ctypes.data_as(ctypes.c_void_p)
        self._handle = lib.rmq_build_f32(ptr, self._n)
        if not self._handle:
            raise MemoryError("rmq_build_f32 returned NULL")
        self._lib = lib

    @property
    def data(self) -> np.ndarray:
        return self._data

    @property
    def n(self) -> int:
        return self._n

    @property
    def index_bytes(self) -> int:
        return int(self._lib.rmq_index_bytes(self._handle))

    @property
    def block_count(self) -> int:
        return int(self._lib.rmq_block_count(self._handle))

    def query(self, left: int, right: int) -> Tuple[float, int]:
        """Return ``(max_value, first_argmax_index)`` for half-open [l, r)."""
        l = int(left)
        r = int(right)
        if not (0 <= l < r <= self._n):
            raise IndexError(f"interval [{l}, {r}) out of range for n={self._n}")
        val = ctypes.c_float()
        idx = self._lib.rmq_query_first(
            self._handle, ctypes.c_int64(l), ctypes.c_int64(r), ctypes.byref(val)
        )
        return float(val.value), int(idx)

    def query_batch(self, pairs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Batch query over an ``(Q, 2)`` int32 array of ``[l, r)`` pairs.

        Returns ``(values float32[Q], indices int32[Q])``.
        """
        p = np.asarray(pairs)
        if p.ndim != 2 or p.shape[1] != 2:
            raise ValueError("pairs must have shape (Q, 2)")
        if p.dtype != np.int32:
            p = p.astype(np.int32, copy=False)
        p = np.ascontiguousarray(p)
        q = int(p.shape[0])
        values = np.empty(q, dtype=np.float32)
        indices = np.empty(q, dtype=np.int32)
        if q:
            self._lib.rmq_batch_pairs_f32(
                self._handle,
                p.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int64(q),
                values.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
        return values, indices

    def decimate(self, left: int, right: int, buckets: int) -> Tuple[np.ndarray, np.ndarray]:
        """Min/max decimation of [l, r) into ``buckets`` bins for plotting."""
        l = int(left)
        r = int(right)
        nb = int(buckets)
        if nb <= 0:
            raise ValueError("buckets must be positive")
        out_min = np.empty(nb, dtype=np.float32)
        out_max = np.empty(nb, dtype=np.float32)
        self._lib.rmq_decimate_f32(
            self._data.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int64(self._n),
            ctypes.c_int64(l),
            ctypes.c_int64(r),
            ctypes.c_int32(nb),
            out_min.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_max.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out_min, out_max

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.rmq_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "RMQEngine":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def load_track(path: Path | str | None = None) -> np.ndarray:
    """Load the replayable float32 sample track."""
    path = Path(path) if path is not None else TRACK_PATH
    a = np.fromfile(path, dtype=np.float32)
    if a.size == 0:
        raise FileNotFoundError(f"empty or missing track: {path}")
    return a
