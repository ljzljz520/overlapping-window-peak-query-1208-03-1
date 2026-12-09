"""Manual per-sample oracle for lab-bench billing.

Independent of the C ledger and of union arithmetic: for each bill (one
(student, bench) pair) it allocates a sample bitmap spanning that bill's
loaded intervals, paints every loaded sample, and counts the set bits.  This
is the "人工逐采样点核算" reference used by the acceptance tools and tests.

The bitmap is per-bill and only covers that bill's min..max span, so the
whole 1M-reservation dataset can be checked without per-sample Python sets.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np


def group_spans(rows: Iterable[Mapping]) -> dict[tuple[int, int], list[tuple[int, int]]]:
    groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for r in rows:
        k = (int(r["student"]), int(r["bench"]))
        groups.setdefault(k, []).append((int(r["actual_start"]), int(r["actual_end"])))
    return groups


def painted_duration(spans: list[tuple[int, int]]) -> int:
    """Count distinct loaded samples by painting a bitmap over the bill span."""
    valid = [(s, e) for s, e in spans if e > s]
    if not valid:
        return 0
    lo = min(s for s, _ in valid)
    hi = max(e for _, e in valid)
    bitmap = np.zeros(hi - lo, dtype=bool)
    for s, e in valid:
        bitmap[s - lo:e - lo] = True
    return int(np.count_nonzero(bitmap))


def bill_totals_per_sample(rows: Iterable[Mapping]) -> dict[tuple[int, int], dict]:
    groups = group_spans(rows)
    out: dict[tuple[int, int], dict] = {}
    for k, spans in groups.items():
        n_empty = sum(1 for s, e in spans if e <= s)
        out[k] = {
            "student": k[0],
            "bench": k[1],
            "duration": painted_duration(spans),
            "n_reservations": len(spans),
            "n_empty": n_empty,
            "n_charged": len(spans) - n_empty,
        }
    return out


def charged_width_sum(spans: list[tuple[int, int]]) -> int:
    """Sum of non-empty interval widths (upper bound on the union)."""
    return sum(e - s for s, e in spans if e > s)
