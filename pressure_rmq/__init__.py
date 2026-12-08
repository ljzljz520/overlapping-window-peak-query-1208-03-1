"""pressure_rmq: overlapping interval maximum / first-argmax query engine.

Public entry point: :class:`RMQEngine`.

The engine is a small C shared library (``src/rmq_engine.c``) built on demand
into ``build/librmq.so``.  It uses a block sparse table and matches NumPy
semantics exactly: ``value = a[l:r].max()`` and
``index = l + int(np.argmax(a[l:r]))`` (first occurrence of the maximum).
"""

from .engine import RMQEngine, build_library, default_track_path, default_query_path

__all__ = [
    "RMQEngine",
    "build_library",
    "default_track_path",
    "default_query_path",
]

__version__ = "1.0.0"
