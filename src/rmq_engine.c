/*
 * pressure_rmq: block sparse-table range maximum query for float32 tracks.
 * See rmq_engine.h for the API and semantics.
 */
#define _POSIX_C_SOURCE 200809L

#include "rmq_engine.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>

#if defined(RMQ_CLI)
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>
#endif

struct RMQ {
    const float *data;
    int64_t n;
    int32_t nb;          /* number of blocks */
    int32_t klevels;     /* number of sparse-table levels */
    int32_t **st;        /* st[k] has nb - (1<<k) + 1 int32 entries */
    uint64_t index_bytes;
#if defined(RMQ_CLI)
    int fd;
    void *map;
    size_t map_bytes;
#endif
};

static inline int32_t first_max_scan(const float *d, int32_t lo, int32_t hi) {
    int32_t best = lo;
    float bv = d[lo];
    for (int32_t i = lo + 1; i < hi; ++i) {
        float v = d[i];
        if (v > bv) {
            bv = v;
            best = i;
        }
    }
    return best;
}

/* Pick the first argmax candidate: larger value wins; exact tie -> smaller
 * sample index (which is the earlier occurrence). */
static inline int32_t pick_first(const float *d, int32_t a, int32_t b) {
    float va = d[a];
    float vb = d[b];
    if (vb > va) return b;
    if (va > vb) return a;
    return a < b ? a : b;
}

/* Core interval query over int32 bounds (n <= 16M fits). */
static inline int32_t query_first_impl(const RMQ *m, int32_t l, int32_t r,
                                      float *out_value) {
    const float *d = m->data;
    int32_t bl = l >> RMQ_BLOCK_SHIFT;
    int32_t br = (r - 1) >> RMQ_BLOCK_SHIFT;
    int32_t best;

    if (bl == br) {
        best = first_max_scan(d, l, r);
    } else {
        /* Left partial/full block: [l, (bl+1)*B). */
        int32_t left_end = (bl + 1) << RMQ_BLOCK_SHIFT;
        best = first_max_scan(d, l, left_end);

        /* Fully covered blocks [bl+1, br) via sparse table. */
        int32_t ml = bl + 1;
        int32_t mr = br;
        if (ml < mr) {
            int32_t len = mr - ml;
            int k = 31 - __builtin_clz((unsigned)len);
            int32_t x = m->st[k][ml];
            int32_t y = m->st[k][mr - (1 << k)];
            int32_t mid = pick_first(d, x, y);
            best = pick_first(d, best, mid);
        }

        /* Right partial block: [br*B, r). */
        int32_t right_start = br << RMQ_BLOCK_SHIFT;
        int32_t rb = first_max_scan(d, right_start, r);
        best = pick_first(d, best, rb);
    }

    if (out_value != NULL) *out_value = d[best];
    return best;
}

RMQ *rmq_build_f32(const float *data, int64_t n) {
    if (data == NULL || n <= 0) {
        errno = EINVAL;
        return NULL;
    }
    RMQ *m = (RMQ *)calloc(1, sizeof(RMQ));
    if (m == NULL) return NULL;
    m->data = data;
    m->n = n;
    m->nb = (int32_t)((n + RMQ_BLOCK_SIZE - 1) >> RMQ_BLOCK_SHIFT);

    m->st = (int32_t **)calloc((size_t)32, sizeof(int32_t *));
    if (m->st == NULL) {
        free(m);
        return NULL;
    }

    /* Level 0: per-block first argmax representatives. */
    int32_t *level0 = (int32_t *)malloc((size_t)m->nb * sizeof(int32_t));
    if (level0 == NULL) {
        free(m->st);
        free(m);
        return NULL;
    }
    m->st[0] = level0;
    m->index_bytes += (uint64_t)m->nb * sizeof(int32_t);

    for (int32_t b = 0; b < m->nb; ++b) {
        int64_t start64 = (int64_t)b << RMQ_BLOCK_SHIFT;
        int32_t start = (int32_t)start64;
        int32_t end = (int32_t)(start64 + RMQ_BLOCK_SIZE);
        if (end > n) end = (int32_t)n;
        level0[b] = first_max_scan(data, start, end);
    }

    /* Sparse table levels.  Only levels whose span can still fit a block
     * range are allocated; nb <= ~250k so 20 levels is plenty. */
    m->klevels = 1;
    while ((1 << m->klevels) <= m->nb) ++m->klevels;

    for (int32_t k = 1; k < m->klevels; ++k) {
        int32_t span = 1 << k;
        int32_t half = 1 << (k - 1);
        int32_t len = m->nb - span + 1;
        int32_t *level = (int32_t *)malloc((size_t)len * sizeof(int32_t));
        if (level == NULL) {
            rmq_destroy(m);
            return NULL;
        }
        const int32_t *prev = m->st[k - 1];
        for (int32_t i = 0; i < len; ++i) {
            level[i] = pick_first(data, prev[i], prev[i + half]);
        }
        m->st[k] = level;
        m->index_bytes += (uint64_t)len * sizeof(int32_t);
    }
    return m;
}

RMQ *rmq_build_file_f32(const char *path, int64_t n_expected,
                        char *err, size_t err_len) {
#if defined(RMQ_CLI)
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        if (err && err_len) snprintf(err, err_len, "open %s: %s", path, strerror(errno));
        return NULL;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        if (err && err_len) snprintf(err, err_len, "fstat: %s", strerror(errno));
        close(fd);
        return NULL;
    }
    size_t bytes = (size_t)st.st_size;
    int64_t n = n_expected > 0 ? n_expected : (int64_t)(bytes / sizeof(float));
    if (n_expected > 0 && bytes != (size_t)n_expected * sizeof(float)) {
        if (err && err_len)
            snprintf(err, err_len, "file size %zu != expected %lld bytes",
                     bytes, (long long)n_expected * (long long)sizeof(float));
        close(fd);
        return NULL;
    }
    void *map = mmap(NULL, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
        if (err && err_len) snprintf(err, err_len, "mmap: %s", strerror(errno));
        close(fd);
        return NULL;
    }
    RMQ *m = rmq_build_f32((const float *)map, n);
    if (m == NULL) {
        munmap(map, bytes);
        close(fd);
        if (err && err_len) snprintf(err, err_len, "build failed");
        return NULL;
    }
    m->fd = fd;
    m->map = map;
    m->map_bytes = bytes;
    return m;
#else
    (void)path; (void)n_expected; (void)err; (void)err_len;
    errno = ENOSYS;
    return NULL;
#endif
}

void rmq_destroy(RMQ *m) {
    if (m == NULL) return;
    if (m->st != NULL) {
        for (int32_t k = 0; k < m->klevels; ++k) free(m->st[k]);
        free(m->st);
    }
#if defined(RMQ_CLI)
    if (m->map != NULL) munmap(m->map, m->map_bytes);
    if (m->fd >= 0) close(m->fd);
#endif
    free(m);
}

int32_t rmq_query_first(const RMQ *m, int64_t l64, int64_t r64, float *out_value) {
    return query_first_impl(m, (int32_t)l64, (int32_t)r64, out_value);
}

/*
 * Batch kernel.  The queries arrive in arbitrary order and touch random
 * 64-byte cache lines across the 64 MiB track and the sparse-table index.
 * For large batches we count-sort query ids by their left block (O(q + nb))
 * and then walk them in address order; the monotonic access stream is
 * prefetched a few queries ahead.  Results are written back at the original
 * query ids, so output order is unchanged.  Small batches use the direct
 * loop to avoid the sorting scratch overhead.
 */
#define RMQ_BATCH_SORT_MIN 2048
#define RMQ_PREFETCH_DIST  8

void rmq_batch_pairs_f32(const RMQ *m, const int32_t *pairs, int64_t q,
                         float *out_values, int32_t *out_indices) {
    if (q <= 0) return;

    if (q < RMQ_BATCH_SORT_MIN) {
        for (int64_t i = 0; i < q; ++i) {
            int32_t l = pairs[2 * i];
            int32_t r = pairs[2 * i + 1];
            out_indices[i] = query_first_impl(m, l, r, &out_values[i]);
        }
        return;
    }

    int32_t nb = m->nb;
    int32_t *cursor = (int32_t *)malloc((size_t)nb * sizeof(int32_t));
    int32_t *order = (int32_t *)malloc((size_t)q * sizeof(int32_t));
    if (cursor == NULL || order == NULL) {
        free(cursor);
        free(order);
        for (int64_t i = 0; i < q; ++i) {
            int32_t l = pairs[2 * i];
            int32_t r = pairs[2 * i + 1];
            out_indices[i] = query_first_impl(m, l, r, &out_values[i]);
        }
        return;
    }

    memset(cursor, 0, (size_t)nb * sizeof(int32_t));
    for (int64_t i = 0; i < q; ++i) {
        ++cursor[pairs[2 * i] >> RMQ_BLOCK_SHIFT];
    }
    int32_t sum = 0;
    for (int32_t b = 0; b < nb; ++b) {
        int32_t c = cursor[b];
        cursor[b] = sum;
        sum += c;
    }
    for (int64_t i = 0; i < q; ++i) {
        int32_t b = pairs[2 * i] >> RMQ_BLOCK_SHIFT;
        order[cursor[b]++] = (int32_t)i;
    }

    const float *d = m->data;
    for (int64_t k = 0; k < q; ++k) {
        if (k + RMQ_PREFETCH_DIST < q) {
            int32_t nid = order[k + RMQ_PREFETCH_DIST];
            int32_t nl = pairs[2 * nid];
            int32_t nr = pairs[2 * nid + 1];
            __builtin_prefetch(&d[nl], 0, 0);
            __builtin_prefetch(&d[nr - 1], 0, 0);
        }
        int32_t id = order[k];
        int32_t l = pairs[2 * id];
        int32_t r = pairs[2 * id + 1];
        out_indices[id] = query_first_impl(m, l, r, &out_values[id]);
    }

    free(cursor);
    free(order);
}

void rmq_decimate_f32(const float *data, int64_t n, int64_t l, int64_t r,
                      int32_t nbuckets, float *out_min, float *out_max) {
    if (nbuckets <= 0) return;
    if (l < 0) l = 0;
    if (r > n) r = n;
    if (r <= l) {
        for (int32_t b = 0; b < nbuckets; ++b) {
            out_min[b] = 0.0f;
            out_max[b] = 0.0f;
        }
        return;
    }
    int64_t span = r - l;
    for (int32_t b = 0; b < nbuckets; ++b) {
        int64_t bs = l + (span * (int64_t)b) / nbuckets;
        int64_t be = l + (span * (int64_t)(b + 1)) / nbuckets;
        if (be <= bs) be = bs + 1;
        float mn = data[bs];
        float mx = data[bs];
        for (int64_t i = bs + 1; i < be; ++i) {
            float v = data[i];
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        out_min[b] = mn;
        out_max[b] = mx;
    }
}

uint64_t rmq_index_bytes(const RMQ *m) { return m ? m->index_bytes : 0; }
int64_t rmq_n(const RMQ *m) { return m ? m->n : 0; }
int32_t rmq_block_count(const RMQ *m) { return m ? m->nb : 0; }

#if defined(RMQ_CLI)
static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int cli_query(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: rmq_cli query <track.f32.bin> <queries.int32pairs.bin> "
                        "<out_values.f32.bin> <out_idx.int32.bin> [n_samples]\n");
        return 2;
    }
    const char *track_path = argv[2];
    const char *qpath = argv[3];
    const char *vpath = argv[4];
    const char *ipath = argv[5];
    int64_t n_expected = argc >= 7 ? strtoll(argv[6], NULL, 10) : 0;

    int qfd = open(qpath, O_RDONLY);
    if (qfd < 0) { perror("open queries"); return 2; }
    struct stat qst;
    if (fstat(qfd, &qst) != 0) { perror("fstat queries"); return 2; }
    size_t qbytes = (size_t)qst.st_size;
    if (qbytes % 8 != 0) { fprintf(stderr, "queries file size not multiple of 8\n"); return 2; }
    int64_t q = (int64_t)(qbytes / 8);
    void *qmap = mmap(NULL, qbytes, PROT_READ, MAP_PRIVATE, qfd, 0);
    if (qmap == MAP_FAILED) { perror("mmap queries"); return 2; }

    char err[256] = {0};
    double t0 = now_seconds();
    RMQ *m = rmq_build_file_f32(track_path, n_expected, err, sizeof(err));
    double t_build = now_seconds() - t0;
    if (!m) { fprintf(stderr, "build failed: %s\n", err); return 1; }

    float *ov = (float *)malloc((size_t)q * sizeof(float));
    int32_t *oi = (int32_t *)malloc((size_t)q * sizeof(int32_t));
    if (!ov || !oi) { perror("malloc outputs"); return 1; }

    double t1 = now_seconds();
    rmq_batch_pairs_f32(m, (const int32_t *)qmap, q, ov, oi);
    double t_query = now_seconds() - t1;

    FILE *vf = fopen(vpath, "wb");
    FILE *jf = fopen(ipath, "wb");
    if (!vf || !jf) { perror("open outputs"); return 1; }
    if (fwrite(ov, sizeof(float), (size_t)q, vf) != (size_t)q ||
        fwrite(oi, sizeof(int32_t), (size_t)q, jf) != (size_t)q) {
        perror("write outputs");
        return 1;
    }
    fclose(vf);
    fclose(jf);

    printf("{\"q\":%lld,\"n\":%lld,\"build_ms\":%.3f,\"query_ms\":%.3f,"
           "\"index_mib\":%.3f}\n",
           (long long)q, (long long)rmq_n(m), t_build * 1e3, t_query * 1e3,
           (double)rmq_index_bytes(m) / (1024.0 * 1024.0));

    free(ov);
    free(oi);
    munmap(qmap, qbytes);
    close(qfd);
    rmq_destroy(m);
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "query") == 0) return cli_query(argc, argv);
    fprintf(stderr,
            "pressure_rmq CLI\n"
            "  rmq_cli query <track.f32.bin> <queries.int32pairs.bin> "
            "<out_values.f32.bin> <out_idx.int32.bin> [n]\n");
    return 2;
}
#endif
