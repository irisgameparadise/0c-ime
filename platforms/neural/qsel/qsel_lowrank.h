/* Low-rank output table (LRTAB／COLD): rows of the vocabulary output table are either hot (stored f16 in the
 * mapped LRTAB tensor) or cold (stored f16 in the cold tail of the file, read back with pread and checked
 * against a per-chunk SHA-256).  For a cold row v the logit is approximated by
 *     a_v = mu.h + c_v.(Q h)          (mu, Q: the mean and a K x D basis; c_v: K f16 coefficients)
 * and the logit the exact path computes for that row lies within a_v + b_v +- eps_v, with eps_v rounded
 * outward (layout and error derivation: lowrank-format.md).  The exact scoring path does not use this module. */
#ifndef QSEL_LOWRANK_H
#define QSEL_LOWRANK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qsel_lr qsel_lr;

enum { QSEL_LR_OK = 0, QSEL_LR_EFORMAT = -1, QSEL_LR_EIO = -2, QSEL_LR_ENOMEM = -3 };

/* Open the table: `blob`/`len` is the mapped LRTAB tensor (must outlive the handle); the cold rows are
 * `cold_len` bytes at absolute file offset `cold_off` of `path` (UTF-8), opened here for reading and never
 * mapped.  V, D: vocabulary rows and width of the model; the blob must agree.  Validates everything in the
 * blob; a damaged blob is QSEL_LR_EFORMAT, an unreadable cold file QSEL_LR_EIO. */
int qsel_lr_open(qsel_lr **out, const uint8_t *blob, size_t len, int V, int D, const char *path, uint64_t cold_off,
                 uint64_t cold_len);
void qsel_lr_close(qsel_lr *lr);

int qsel_lr_ncold(const qsel_lr *lr);
int qsel_lr_nhot(const qsel_lr *lr);
/* >= 0: cold index of vocabulary row v; -1: hot row. */
int qsel_lr_cold_index(const qsel_lr *lr, int v);

/* Row v of the table as f16 bits (D values).  Hot rows are copied from the mapping; cold rows are read from
 * the file, with the chunk they sit in verified (QSEL_LR_EIO on a read error or a hash mismatch). */
int qsel_lr_row(const qsel_lr *lr, int v, uint16_t *out);
/* Pointer to row v as f16 (little-endian host): a hot row inside the mapping, or a row of `cold_all`, the
 * whole cold section as returned by qsel_lr_read_cold(lr, 0, ncold, ...).  v must be in range. */
const uint16_t *qsel_lr_row_ptr(const qsel_lr *lr, int v, const uint16_t *cold_all);
/* Cold rows c0 .. c0+n-1 in one read (the whole-table fallback), every chunk verified. */
int qsel_lr_read_cold(const qsel_lr *lr, int c0, int n, uint16_t *out);

/* Per-node preparation for one hidden vector h (D floats): done once, then used for every cold row. */
typedef struct {
    double hn;      /* upper bound of |h| */
    double Hp;      /* upper bound of |h-perp|, the part of h outside the span of Q's rows */
    double Qn;      /* upper bound of |q|, q = Q h */
    double Ea0;     /* terms of E_a that do not depend on the row's own a_v */
    double qhn;     /* |q^| */
    double mh;      /* mu . h (double) */
    float qt[256];  /* q~ = fl32(q^), K <= 256 */
    int K;
} qsel_lr_ctx;

int qsel_lr_prepare(const qsel_lr *lr, const float *h, qsel_lr_ctx *ctx);

/* Interval for the logit of cold row c (bias b included): lo <= (float result of the exact f16 dot product
 * h.w_v followed by + b) <= hi, for any accumulation order including FMA.  eps is rounded up. */
void qsel_lr_cold_bound(const qsel_lr *lr, const qsel_lr_ctx *ctx, int c, float bias, float *lo, float *hi);

/* The stored upper bound of |w_v| over the whole table. */
double qsel_lr_wmax(const qsel_lr *lr);

/* Test hook: scale all errors (only meaningful for mutation tests). */
void qsel_lr_set_eps_scale(qsel_lr *lr, double scale);

#ifdef __cplusplus
}
#endif
#endif
