/*
 * settlement: lab-bench occupancy billing over confirmed pressure-waveform
 * load segments.  See settlement.h for the billing contract.
 *
 * Cold open is fed a structure-of-arrays view over a dense reservation store
 * plus a stable radix sort of a composite (student, bench, actual_start) key.
 * Bills are then computed in parallel over contiguous group runs, and a
 * single-reservation edit only re-sorts and re-unions that one group.
 *
 * The record arrays live in the caller's memory.  When an edit moves a
 * reservation's actual_start, the sorted `order` entry must relocate to keep
 * the group's run sorted; that relocation is O(group size), never O(N).
 */
#define _POSIX_C_SOURCE 200809L

#include "settlement.h"

#include <errno.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* Composite key bit budget: the track has 16M samples (25 bits suffice) and
 * the lab roster keeps student/bench ids small.  Out-of-budget ids are rejected. */
#define STUDENT_MAX ((int64_t)(SETTLE_STUDENT_MAX - 1))
#define BENCH_MAX   ((int64_t)(SETTLE_BENCH_MAX - 1))
#define START_MAX   ((int64_t)(SETTLE_START_MAX))

static inline uint64_t make_key(int32_t student, int32_t bench, int32_t start) {
    return ((uint64_t)(uint32_t)student << 38) |
           ((uint64_t)(uint32_t)bench << 25) |
           (uint64_t)(uint32_t)start;
}

static int64_t union_sorted_runs(const SettleInput *in, const int32_t *order,
                                 int64_t lo, int64_t hi, int64_t *n_empty,
                                 int64_t *n_charged) {
    int64_t total = 0;
    int64_t cur_start = 0, cur_end = 0;
    int have = 0;
    int64_t ne = 0, nc = 0;
    for (int64_t j = lo; j < hi; ++j) {
        int32_t id = order[j];
        int64_t s = in->act_start[id];
        int64_t e = in->act_end[id];
        if (e <= s) {
            ++ne;
            continue;
        }
        ++nc;
        if (!have) {
            cur_start = s; cur_end = e; have = 1;
        } else if (s > cur_end) {
            total += cur_end - cur_start;
            cur_start = s; cur_end = e;
        } else if (e > cur_end) {
            cur_end = e;
        }
    }
    if (have) total += cur_end - cur_start;
    if (n_empty) *n_empty = ne;
    if (n_charged) *n_charged = nc;
    return total;
}

typedef struct { int64_t s, e; } Span;

static int cmp_span(const void *pa, const void *pb) {
    const Span *a = (const Span *)pa;
    const Span *b = (const Span *)pb;
    if (a->s < b->s) return -1;
    if (a->s > b->s) return 1;
    if (a->e < b->e) return -1;
    if (a->e > b->e) return 1;
    return 0;
}

/* Sliding union over an already start-sorted run (sorted by s, then e). */
static int64_t union_runs(const Span *sp, int64_t n) {
    int64_t total = 0, cur_start = 0, cur_end = 0;
    int have = 0;
    for (int64_t i = 0; i < n; ++i) {
        int64_t s = sp[i].s, e = sp[i].e;
        if (!have) { cur_start = s; cur_end = e; have = 1; }
        else if (s > cur_end) { total += cur_end - cur_start; cur_start = s; cur_end = e; }
        else if (e > cur_end) { cur_end = e; }
    }
    if (have) total += cur_end - cur_start;
    return total;
}

int64_t settle_union_len(const int64_t *starts, const int64_t *ends, int64_t n) {
    if (starts == NULL || ends == NULL || n <= 0) return 0;
    int64_t nvalid = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (ends[i] > starts[i]) ++nvalid;
    }
    if (nvalid == 0) return 0;
    Span *sp = (Span *)malloc((size_t)nvalid * sizeof(Span));
    if (sp == NULL) return -1;
    int64_t k = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (ends[i] > starts[i]) { sp[k].s = starts[i]; sp[k].e = ends[i]; ++k; }
    }
    qsort(sp, (size_t)nvalid, sizeof(Span), cmp_span);
    int64_t total = union_runs(sp, nvalid);
    free(sp);
    return total;
}

/* Stable LSD radix sort of `order` by the 8 bytes of key[].  8 passes leave
 * the result back in `order`. */
static void radix_sort(int32_t *order, int32_t *scratch, const uint64_t *key,
                       int64_t n) {
    int32_t *src = order;
    int32_t *dst = scratch;
    for (int pass = 0; pass < 8; ++pass) {
        int shift = pass * 8;
        int64_t count[256] = {0};
        for (int64_t i = 0; i < n; ++i) {
            uint32_t digit = (uint32_t)((key[src[i]] >> shift) & 0xFF);
            ++count[digit];
        }
        int64_t pos = 0;
        for (int d = 0; d < 256; ++d) {
            int64_t c = count[d];
            count[d] = pos;
            pos += c;
        }
        for (int64_t i = 0; i < n; ++i) {
            int32_t id = src[i];
            uint32_t digit = (uint32_t)((key[id] >> shift) & 0xFF);
            dst[count[digit]++] = id;
        }
        int32_t *t = src;
        src = dst;
        dst = t;
    }
    /* Even pass count: src == order again; defensive copy for clarity. */
    if (src != order) memcpy(order, src, (size_t)n * sizeof(int32_t));
}

static int validate_input(const SettleInput *in) {
    if (in == NULL || in->n < 0) return 0;
    if (in->n == 0) return 1;
    if (in->student == NULL || in->bench == NULL ||
        in->sub_start == NULL || in->sub_end == NULL ||
        in->act_start == NULL || in->act_end == NULL) return 0;
    for (int64_t i = 0; i < in->n; ++i) {
        int64_t s = in->student[i];
        int64_t b = in->bench[i];
        int64_t a0 = in->act_start[i];
        if (s < 0 || s >= STUDENT_MAX || b < 0 || b >= BENCH_MAX ||
            a0 < 0 || a0 >= START_MAX) {
            return 0;
        }
    }
    return 1;
}

static void bill_one_group(const SettleInput *in, const int32_t *order,
                           int64_t lo, int64_t hi, SettleBill *out) {
    int32_t first = order[lo];
    out->student = in->student[first];
    out->bench = in->bench[first];
    out->n_reservations = hi - lo;
    out->duration = union_sorted_runs(in, order, lo, hi,
                                      &out->n_empty, &out->n_charged);
}

typedef struct {
    const SettleInput *in;
    const int32_t *order;
    const int64_t *group_lo;
    SettleBill *bills;
    int64_t g_begin;
    int64_t g_end;
} BillWorker;

static void *bill_worker_main(void *p) {
    BillWorker *w = (BillWorker *)p;
    for (int64_t g = w->g_begin; g < w->g_end; ++g)
        bill_one_group(w->in, w->order, w->group_lo[g], w->group_lo[g + 1],
                       &w->bills[g]);
    return NULL;
}

static int resolve_threads(int requested) {
    if (requested > 0) return requested;
    long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    if (cpus < 1) cpus = 1;
    if (cpus > 4) cpus = 4;
    return (int)cpus;
}

SettleLedger *settle_cold_build(const SettleInput *in, int nthreads) {
    errno = 0;
    if (!validate_input(in)) {
        errno = EINVAL;
        return NULL;
    }
    SettleLedger *led = (SettleLedger *)calloc(1, sizeof(SettleLedger));
    if (led == NULL) return NULL;
    led->n_records = in->n;

    int64_t n = in->n;
    if (n == 0) {
        led->group_lo = (int64_t *)malloc(sizeof(int64_t));
        if (!led->group_lo) { free(led); return NULL; }
        led->group_lo[0] = 0;
        return led;
    }

    int32_t *order = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *scratch = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    uint64_t *key = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
    if (order == NULL || scratch == NULL || key == NULL) {
        free(order); free(scratch); free(key); free(led);
        errno = ENOMEM;
        return NULL;
    }
    for (int64_t i = 0; i < n; ++i) {
        order[i] = (int32_t)i;
        key[i] = make_key(in->student[i], in->bench[i], in->act_start[i]);
    }
    radix_sort(order, scratch, key, n);
    free(scratch);
    free(key);

    int64_t n_groups = 1;
    int32_t last_s = in->student[order[0]], last_b = in->bench[order[0]];
    for (int64_t i = 1; i < n; ++i) {
        int32_t s = in->student[order[i]], b = in->bench[order[i]];
        if (s != last_s || b != last_b) {
            ++n_groups;
            last_s = s; last_b = b;
        }
    }

    int64_t *group_lo = (int64_t *)malloc((size_t)(n_groups + 1) * sizeof(int64_t));
    SettleBill *bills = (SettleBill *)malloc((size_t)n_groups * sizeof(SettleBill));
    int32_t *rec_group = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    if (group_lo == NULL || bills == NULL || rec_group == NULL) {
        free(order); free(group_lo); free(bills); free(rec_group); free(led);
        errno = ENOMEM;
        return NULL;
    }

    group_lo[0] = 0;
    int64_t g = 0;
    last_s = in->student[order[0]]; last_b = in->bench[order[0]];
    for (int64_t i = 1; i < n; ++i) {
        int32_t s = in->student[order[i]], b = in->bench[order[i]];
        if (s != last_s || b != last_b) {
            group_lo[++g] = i;
            last_s = s; last_b = b;
        }
    }
    group_lo[n_groups] = n;
    for (int64_t gi = 0; gi < n_groups; ++gi)
        for (int64_t j = group_lo[gi]; j < group_lo[gi + 1]; ++j)
            rec_group[order[j]] = (int32_t)gi;

    led->n_bills = n_groups;
    led->order = order;
    led->group_lo = group_lo;
    led->rec_group = rec_group;
    led->bills = bills;

    int nt = resolve_threads(nthreads);
    if (nt > n_groups) nt = (int)n_groups;
    if (nt < 1) nt = 1;
    if (nt > 64) nt = 64;
    led->nthreads_used = nt;

    if (nt == 1) {
        BillWorker w = {in, order, group_lo, bills, 0, n_groups};
        bill_worker_main(&w);
        return led;
    }

    pthread_t threads[64];
    BillWorker args[64];
    int started = 0;
    for (int t = 0; t < nt; ++t) {
        args[t].in = in; args[t].order = order; args[t].group_lo = group_lo;
        args[t].bills = bills;
        args[t].g_begin = (n_groups * (int64_t)t) / nt;
        args[t].g_end = (n_groups * (int64_t)(t + 1)) / nt;
        if (pthread_create(&threads[t], NULL, bill_worker_main, &args[t]) != 0)
            break;
        ++started;
    }
    if (started < nt) {
        BillWorker w = {in, order, group_lo, bills,
                        (n_groups * (int64_t)started) / nt, n_groups};
        bill_worker_main(&w);
    }
    for (int t = 0; t < started; ++t) pthread_join(threads[t], NULL);
    return led;
}

/* Re-sort one group's run by (actual_start, id) in place.  Thread-local so
 * concurrent confirms on different groups never share the sort context. */
static _Thread_local const SettleInput *g_sort_in;

static int cmp_start(const void *pa, const void *pb) {
    int32_t a = *(const int32_t *)pa;
    int32_t b = *(const int32_t *)pb;
    int64_t sa = g_sort_in->act_start[a];
    int64_t sb = g_sort_in->act_start[b];
    if (sa < sb) return -1;
    if (sa > sb) return 1;
    if (a < b) return -1;
    if (a > b) return 1;
    return 0;
}

SettleBill settle_recompute(const SettleInput *in, SettleLedger *led, int64_t g) {
    SettleBill zero = {0, 0, 0, 0, 0, 0};
    if (led == NULL || g < 0 || g >= led->n_bills) return zero;
    int64_t lo = led->group_lo[g];
    int64_t hi = led->group_lo[g + 1];
    if (hi > lo) {
        g_sort_in = in;
        qsort(&led->order[lo], (size_t)(hi - lo), sizeof(int32_t), cmp_start);
    }
    SettleBill bill;
    if (hi > lo) bill_one_group(in, led->order, lo, hi, &bill);
    else bill = zero;
    led->bills[g] = bill;
    return bill;
}

void settle_set_span(SettleInput *in, SettleLedger *led, int64_t record,
                     int64_t actual_start, int64_t actual_end) {
    in->act_start[record] = actual_start;
    in->act_end[record] = actual_end;
    int64_t g = led->rec_group[record];
    settle_recompute(in, led, g);
}

void settle_ledger_free(SettleLedger *led) {
    if (led == NULL) return;
    free(led->bills);
    free(led->order);
    free(led->group_lo);
    free(led->rec_group);
    free(led);
}

int64_t settle_ledger_bills(const SettleLedger *led) {
    return led ? led->n_bills : 0;
}

int64_t settle_ledger_records(const SettleLedger *led) {
    return led ? led->n_records : 0;
}

int settle_ledger_threads(const SettleLedger *led) {
    return led ? led->nthreads_used : 0;
}

int32_t settle_ledger_group_of(const SettleLedger *led, int64_t record) {
    if (led == NULL || record < 0 || record >= led->n_records) return -1;
    return led->rec_group[record];
}
