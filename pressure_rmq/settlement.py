"""ctypes binding + data model for the lab-bench occupancy settlement core.

The reservation store is a structure-of-arrays file (see ``src/settlement.h``);
each column is mmap-able with ``np.fromfile`` (``mmap_mode="r"``) and passed
straight to the C ledger, so a 1M-reservation cold open never materializes
per-row Python objects.

Billing contract:
  * bill = one (student, bench) pair;
  * duration = union length of that pair's non-empty confirmed loaded
    intervals, so overlapping reservations on the same bench are charged
    once and waveform viewing never adds charge;
  * empty reservation (actual_end <= actual_start) is never billed.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "settlement.c"
HEADER = ROOT / "src" / "settlement.h"
BUILD_DIR = ROOT / "build"
LIB_PATH = BUILD_DIR / "libsettlement.so"

DATA_DIR = ROOT / "data"
RESERVATIONS_PATH = DATA_DIR / "reservations.bin"
RESERVATIONS_MANIFEST_PATH = DATA_DIR / "reservations_manifest.json"

# Store layout matches SettleInput and the on-disk column order.
STORE_FIELDS = (
    "student", "bench", "submitted_start", "submitted_end",
    "actual_start", "actual_end",
)
STORE_DTYPES = {
    "student": np.dtype("<i4"),
    "bench": np.dtype("<i4"),
    "submitted_start": np.dtype("<i8"),
    "submitted_end": np.dtype("<i8"),
    "actual_start": np.dtype("<i8"),
    "actual_end": np.dtype("<i8"),
}
STORE_NBYTES = {
    "student": 4, "bench": 4,
    "submitted_start": 8, "submitted_end": 8,
    "actual_start": 8, "actual_end": 8,
}
RECORD_BYTES = sum(STORE_NBYTES.values())  # 40
assert RECORD_BYTES == 40


def build_library(verbose: bool = False) -> Path:
    """Compile the settlement shared library if stale."""
    if LIB_PATH.exists() and SRC.exists() and LIB_PATH.stat().st_mtime >= SRC.stat().st_mtime:
        return LIB_PATH
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        os.environ.get("CC", "gcc"), "-O3", "-std=c11", "-fPIC",
        "-Wall", "-Wextra", "-shared", str(SRC), "-o", str(LIB_PATH), "-lpthread",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"failed to build settlement library:\n$ {' '.join(cmd)}\n{proc.stderr}")
    if verbose:
        print(f"built {LIB_PATH}")
    return LIB_PATH


class _SettleBillStruct(ctypes.Structure):
    _fields_ = [
        ("student", ctypes.c_int32),
        ("bench", ctypes.c_int32),
        ("duration", ctypes.c_int64),
        ("n_reservations", ctypes.c_int64),
        ("n_empty", ctypes.c_int64),
        ("n_charged", ctypes.c_int64),
    ]


class _SettleInputStruct(ctypes.Structure):
    _fields_ = [
        ("n", ctypes.c_int64),
        ("student", ctypes.c_void_p),
        ("bench", ctypes.c_void_p),
        ("sub_start", ctypes.c_void_p),
        ("sub_end", ctypes.c_void_p),
        ("act_start", ctypes.c_void_p),
        ("act_end", ctypes.c_void_p),
    ]


class _SettleLedgerStruct(ctypes.Structure):
    _fields_ = [
        ("bills", ctypes.c_void_p),
        ("n_bills", ctypes.c_int64),
        ("n_records", ctypes.c_int64),
        ("order", ctypes.c_void_p),
        ("group_lo", ctypes.c_void_p),
        ("rec_group", ctypes.c_void_p),
        ("nthreads_used", ctypes.c_int),
    ]


class _Lib:
    def __init__(self) -> None:
        path = build_library()
        self.lib = ctypes.CDLL(str(path))
        L = self.lib
        L.settle_cold_build.argtypes = [ctypes.POINTER(_SettleInputStruct), ctypes.c_int]
        L.settle_cold_build.restype = ctypes.POINTER(_SettleLedgerStruct)
        L.settle_recompute.argtypes = [ctypes.POINTER(_SettleInputStruct),
                                       ctypes.POINTER(_SettleLedgerStruct), ctypes.c_int64]
        L.settle_recompute.restype = _SettleBillStruct
        L.settle_set_span.argtypes = [ctypes.POINTER(_SettleInputStruct),
                                      ctypes.POINTER(_SettleLedgerStruct),
                                      ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
        L.settle_set_span.restype = None
        L.settle_ledger_free.argtypes = [ctypes.POINTER(_SettleLedgerStruct)]
        L.settle_ledger_free.restype = None
        L.settle_union_len.argtypes = [ctypes.POINTER(ctypes.c_int64),
                                       ctypes.POINTER(ctypes.c_int64), ctypes.c_int64]
        L.settle_union_len.restype = ctypes.c_int64
        L.settle_ledger_group_of.argtypes = [ctypes.POINTER(_SettleLedgerStruct), ctypes.c_int64]
        L.settle_ledger_group_of.restype = ctypes.c_int32
        L.settle_ledger_threads.argtypes = [ctypes.POINTER(_SettleLedgerStruct)]
        L.settle_ledger_threads.restype = ctypes.c_int


_LIB: _Lib | None = None


def _get_lib() -> _Lib:
    global _LIB
    if _LIB is None:
        _LIB = _Lib()
    return _LIB


def _ptr(arr: np.ndarray) -> ctypes.c_void_p:
    return ctypes.c_void_p(arr.ctypes.data)


def union_len(starts: Iterable[int], ends: Iterable[int]) -> int:
    """Reference union length via the C helper."""
    s = np.ascontiguousarray(np.asarray(list(starts), dtype=np.int64))
    e = np.ascontiguousarray(np.asarray(list(ends), dtype=np.int64))
    n = int(s.shape[0])
    if n == 0:
        return 0
    return int(_get_lib().lib.settle_union_len(
        s.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        e.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), n))


@dataclass
class Bill:
    student: int
    bench: int
    duration: int
    n_reservations: int
    n_empty: int
    n_charged: int


class ReservationStore:
    """Column views over the reservation store; writable columns are copied."""

    def __init__(self, cols: dict[str, np.ndarray]):
        self.n = int(cols["student"].shape[0])
        self.cols: dict[str, np.ndarray] = {}
        self.writable: dict[str, np.ndarray] = {}
        for name in STORE_FIELDS:
            a = np.ascontiguousarray(cols[name], dtype=STORE_DTYPES[name])
            self.cols[name] = a
        # Copy the columns the ledger mutates so mmap-backed stores stay safe.
        self.cols["actual_start"] = np.array(self.cols["actual_start"], copy=True)
        self.cols["actual_end"] = np.array(self.cols["actual_end"], copy=True)

        self._in = _SettleInputStruct()
        self._in.n = self.n
        self._in.student = _ptr(self.cols["student"])
        self._in.bench = _ptr(self.cols["bench"])
        self._in.sub_start = _ptr(self.cols["submitted_start"])
        self._in.sub_end = _ptr(self.cols["submitted_end"])
        self._in.act_start = _ptr(self.cols["actual_start"])
        self._in.act_end = _ptr(self.cols["actual_end"])

    @classmethod
    def from_file(cls, path: Path | str | None = None, mmap: bool = True) -> "ReservationStore":
        p = Path(path) if path is not None else RESERVATIONS_PATH
        cols = read_store(p, mmap=mmap)
        return cls(cols)

    def actual(self, i: int) -> tuple[int, int]:
        return int(self.cols["actual_start"][i]), int(self.cols["actual_end"][i])

    def submitted(self, i: int) -> tuple[int, int]:
        return int(self.cols["submitted_start"][i]), int(self.cols["submitted_end"][i])

    def key(self, i: int) -> tuple[int, int]:
        return int(self.cols["student"][i]), int(self.cols["bench"][i])

    def row(self, i: int) -> dict:
        return {name: int(self.cols[name][i]) for name in STORE_FIELDS}


def read_store(path: Path, mmap: bool = False) -> dict[str, np.ndarray]:
    """Read the SoA store by column offsets (no row interleaving)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"missing reservation store: {p}")
    n = int(p.stat().st_size // RECORD_BYTES)
    out: dict[str, np.ndarray] = {}
    offset = 0
    for name in STORE_FIELDS:
        nb = STORE_NBYTES[name]
        dt = STORE_DTYPES[name]
        if mmap:
            out[name] = np.memmap(p, dtype=dt, mode="r", offset=offset, shape=(n,))
        else:
            out[name] = np.fromfile(p, dtype=dt, count=n, offset=offset)
        offset += n * nb
    return out


def write_store(path: Path | str, cols: dict[str, np.ndarray]) -> None:
    p = Path(path)
    with p.open("wb") as f:
        for name in STORE_FIELDS:
            np.ascontiguousarray(cols[name], dtype=STORE_DTYPES[name]).tofile(f)


class Ledger:
    """Cold-built billing ledger over a ReservationStore."""

    def __init__(self, store: ReservationStore, nthreads: int = 0):
        self.store = store
        self._lib = _get_lib().lib
        self._led = self._lib.settle_cold_build(ctypes.byref(store._in), int(nthreads))
        if not self._led:
            raise MemoryError("settle_cold_build returned NULL")
        self.n_bills = int(self._led.contents.n_bills)
        self.n_records = int(self._led.contents.n_records)

    @property
    def nthreads_used(self) -> int:
        return int(self._lib.settle_ledger_threads(self._led))

    def _bill_struct(self, g: int) -> _SettleBillStruct:
        arr = ctypes.cast(self._led.contents.bills, ctypes.POINTER(_SettleBillStruct))
        return arr[g]

    @staticmethod
    def _to_bill(b: _SettleBillStruct) -> Bill:
        return Bill(int(b.student), int(b.bench), int(b.duration),
                    int(b.n_reservations), int(b.n_empty), int(b.n_charged))

    def bills(self) -> list[Bill]:
        return [self._to_bill(self._bill_struct(g)) for g in range(self.n_bills)]

    def group_of(self, record: int) -> int:
        return int(self._lib.settle_ledger_group_of(self._led, int(record)))

    def bill_of_record(self, record: int) -> Bill:
        g = self.group_of(record)
        if g < 0:
            raise IndexError(f"record {record} out of range")
        return self._to_bill(self._bill_struct(g))

    def recompute_group(self, g: int) -> Bill:
        b = self._lib.settle_recompute(ctypes.byref(self.store._in), self._led, int(g))
        return self._to_bill(b)

    def confirm(self, record: int, actual_start: int, actual_end: int) -> Bill:
        """Write the teacher-confirmed loaded interval and refresh its bill."""
        self.store.cols["actual_start"][record] = int(actual_start)
        self.store.cols["actual_end"][record] = int(actual_end)
        return self.recompute_group(self.group_of(record))

    def close(self) -> None:
        if getattr(self, "_led", None):
            self._lib.settle_ledger_free(self._led)
            self._led = None

    def __enter__(self) -> "Ledger":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def load_reservations(path: Path | str | None = None, mmap: bool = True) -> ReservationStore:
    return ReservationStore.from_file(path, mmap=mmap)


def default_reservations_path() -> Path:
    return RESERVATIONS_PATH
