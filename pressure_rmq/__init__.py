"""pressure_rmq: overlapping interval maximum / first-argmax query engine,
plus the lab-bench occupancy settlement ledger.

Public entry points:
  * :class:`RMQEngine` — pressure-waveform range-max queries over float32.
  * :class:`ReservationStore`, :class:`Ledger` — lab-bench billing.

The engines are small C shared libraries (``src/rmq_engine.c``,
``src/settlement.c``) built on demand into ``build/``.
"""

from .engine import RMQEngine, build_library, default_track_path, default_query_path
from .settlement import (
    Bill, Ledger, ReservationStore, build_library as build_settlement_library,
    load_reservations, union_len,
)

__all__ = [
    "RMQEngine",
    "build_library",
    "default_track_path",
    "default_query_path",
    "Bill",
    "Ledger",
    "ReservationStore",
    "build_settlement_library",
    "load_reservations",
    "union_len",
]

__version__ = "1.1.0"
