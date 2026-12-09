/*
 * settlement: lab-bench occupancy billing over confirmed pressure-waveform
 * load segments.
 *
 * Domain:
 *   A reservation row belongs to (student, bench) and carries the student's
 *   requested interval plus the teacher-confirmed actual loaded interval
 *   [actual_start, actual_end) in bench sample indices.  A reservation with
 *   actual_end <= actual_start is empty and is never billed.
 *
 *   A bill covers one (student, bench) pair.  Its duration is the union
 *   length of the non-empty loaded intervals: overlapping reservations on the
 *   same bench by the same student are charged once.  Viewing or dragging the
 *   waveform never edits these fields, so it cannot create charges.
 *
 * Reservation store: structure-of-arrays, one dense numpy buffer loaded from
 * `data/reservations.bin` (little-endian, field order below, no padding):
 *   int32  student[n]
 *   int32  bench[n]
 *   int64  submitted_start[n]
 *   int64  submitted_end[n]
 *   int64  actual_start[n]
 *   int64  actual_end[n]
 * Total 40 bytes per reservation.  Record index n is the reservation id.
 */
#ifndef SETTLEMENT_H
#define SETTLEMENT_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SETTLE_STUDENT_MAX ((int64_t)1 << 21)
#define SETTLE_BENCH_MAX   ((int64_t)1 << 13)
#define SETTLE_START_MAX   ((int64_t)1 << 25)   /* 33,554,432 > 16M samples */

typedef struct {
    int32_t student;
    int32_t bench;
    int64_t duration;         /* union length of loaded samples */
    int64_t n_reservations;   /* rows in this bill */
    int64_t n_empty;          /* actual_end <= actual_start: not billed */
    int64_t n_charged;        /* non-empty rows */
} SettleBill;

_Static_assert(sizeof(SettleBill) == 40, "SettleBill must be 40 bytes");

/* Structure-of-arrays view over a dense reservation store.  The caller owns
 * every array and keeps them alive for the ledger lifetime; act_start/act_end
 * are writable so a confirm can recompute a single bill in place. */
typedef struct {
    int64_t n;
    const int32_t *student;   /* int32[n] */
    const int32_t *bench;     /* int32[n] */
    const int64_t *sub_start; /* int64[n] */
    const int64_t *sub_end;   /* int64[n] */
    int64_t *act_start;       /* int64[n], writable */
    int64_t *act_end;         /* int64[n], writable */
} SettleInput;

typedef struct {
    SettleBill *bills;
    int64_t n_bills;
    int64_t n_records;
    /* Member order sorted by (student, bench, actual_start, id):
     * order[group_lo[g] .. group_lo[g+1]) are record ids of bill g. */
    int32_t *order;
    int64_t *group_lo;
    int32_t *rec_group;       /* int32[n]: bill index of each record */
    int nthreads_used;
} SettleLedger;

/* Union length of half-open integer intervals [starts[i], ends[i]).
 * Invalid (end <= start) entries are skipped.  Adjacent intervals merge. */
int64_t settle_union_len(const int64_t *starts, const int64_t *ends, int64_t n);

/* Cold open: sort all records by (student, bench, actual_start, id), find the
 * groups and compute every bill on up to `nthreads` workers (<=0 picks
 * min(4, online CPUs)).  Returns NULL on OOM / invalid input (errno set). */
SettleLedger *settle_cold_build(const SettleInput *in, int nthreads);

/* Recompute one bill after its members' loaded intervals changed.  The
 * caller must have written the new act_start/act_end into SettleInput;
 * only that group's run is re-sorted and re-unioned. */
SettleBill settle_recompute(const SettleInput *in, SettleLedger *led, int64_t g);

/* Convenience: write one record's confirmed interval, then recompute its bill. */
void settle_set_span(SettleInput *in, SettleLedger *led, int64_t record,
                     int64_t actual_start, int64_t actual_end);

void settle_ledger_free(SettleLedger *led);

int64_t settle_ledger_bills(const SettleLedger *led);
int64_t settle_ledger_records(const SettleLedger *led);
int settle_ledger_threads(const SettleLedger *led);
int32_t settle_ledger_group_of(const SettleLedger *led, int64_t record);

#ifdef __cplusplus
}
#endif

#endif /* SETTLEMENT_H */
