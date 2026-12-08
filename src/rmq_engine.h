/*
 * pressure_rmq: block sparse-table range maximum query for float32 tracks.
 *
 * Semantics match numpy:  max over [l, r)  and  argmax = FIRST index of the
 * maximum (strict ">" updates while scanning left to right).
 *
 * Block size is 64 samples.  A sparse table over per-block first-argmax
 * representatives gives O(1) block-range RMQ; edge blocks are scanned at
 * most 64 samples each.  The engine is single-threaded and never copies the
 * track: it references the caller's float32 buffer (or a read-only mmap).
 */
#ifndef PRESSURE_RMQ_ENGINE_H
#define PRESSURE_RMQ_ENGINE_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RMQ_BLOCK_SHIFT 6
#define RMQ_BLOCK_SIZE  (1 << RMQ_BLOCK_SHIFT) /* 64 */

typedef struct RMQ RMQ;

/* Build an index over an existing float32 array of n elements.
 * The caller owns `data` and must keep it alive for the RMQ lifetime.
 * Returns NULL on allocation failure (errno is left from malloc). */
RMQ *rmq_build_f32(const float *data, int64_t n);

/* Build over a raw little-endian float32 file via read-only mmap.
 * If n_expected > 0 the file size must equal n_expected*4; otherwise n is
 * derived from the file size.  On failure returns NULL and fills err. */
RMQ *rmq_build_file_f32(const char *path, int64_t n_expected,
                        char *err, size_t err_len);

void rmq_destroy(RMQ *m);

/* First argmax index in half-open interval [l, r).  Writes the max value to
 * *out_value.  No bounds checking; callers must pass 0 <= l < r <= n. */
int32_t rmq_query_first(const RMQ *m, int64_t l, int64_t r, float *out_value);

/* Batch over interleaved int32 pairs [l0,r0,l1,r1,...] of length 2*q.
 * Writes q max values (float32) and q first-argmax indices (int32). */
void rmq_batch_pairs_f32(const RMQ *m, const int32_t *pairs, int64_t q,
                         float *out_values, int32_t *out_indices);

/* Per-bucket min/max decimation of [l, r) into nb buckets for rendering.
 * Buckets partition the range proportionally; every sample is scanned once. */
void rmq_decimate_f32(const float *data, int64_t n, int64_t l, int64_t r,
                       int32_t nbuckets, float *out_min, float *out_max);

/* Bytes allocated by the index structure itself (not counting the track). */
uint64_t rmq_index_bytes(const RMQ *m);

int64_t rmq_n(const RMQ *m);
int32_t rmq_block_count(const RMQ *m);

#ifdef __cplusplus
}
#endif

#endif /* PRESSURE_RMQ_ENGINE_H */
