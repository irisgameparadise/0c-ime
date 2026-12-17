/* Low-rank output table: see qsel_lowrank.h.  The error terms follow the derivation in lowrank-format.md
 * (every term is an upper bound evaluated in double and rounded outward at the end). */
#if defined(__linux__) || defined(__ANDROID__)
#define _GNU_SOURCE
#endif
#include "qsel_lowrank.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

/* ---- SHA-256 ---- */
typedef struct {
    uint32_t h[8];
    uint8_t buf[64];
    uint64_t n;
    size_t used;
} sha_t;

static const uint32_t K256[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
    0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
    0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
    0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
    0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
    0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
    0xc67178f2};
#define ROR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))

static void sha_block(sha_t *s, const uint8_t *p) {
    uint32_t w[64], a, b, c, d, e, f, g, h;
    for (int i = 0; i < 16; i++)
        w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = ROR(w[i - 15], 7) ^ ROR(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = ROR(w[i - 2], 17) ^ ROR(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    a = s->h[0], b = s->h[1], c = s->h[2], d = s->h[3], e = s->h[4], f = s->h[5], g = s->h[6], h = s->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t t1 = h + (ROR(e, 6) ^ ROR(e, 11) ^ ROR(e, 25)) + ((e & f) ^ (~e & g)) + K256[i] + w[i];
        uint32_t t2 = (ROR(a, 2) ^ ROR(a, 13) ^ ROR(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
        h = g, g = f, f = e, e = d + t1, d = c, c = b, b = a, a = t1 + t2;
    }
    s->h[0] += a, s->h[1] += b, s->h[2] += c, s->h[3] += d, s->h[4] += e, s->h[5] += f, s->h[6] += g, s->h[7] += h;
}

static void sha_init(sha_t *s) {
    static const uint32_t iv[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                   0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    memcpy(s->h, iv, sizeof iv);
    s->n = 0, s->used = 0;
}

static void sha_update(sha_t *s, const uint8_t *p, size_t n) {
    s->n += n;
    while (n) {
        size_t k = 64 - s->used < n ? 64 - s->used : n;
        memcpy(s->buf + s->used, p, k);
        s->used += k, p += k, n -= k;
        if (s->used == 64) sha_block(s, s->buf), s->used = 0;
    }
}

static void sha_final(sha_t *s, uint8_t out[32]) {
    uint64_t bits = s->n * 8;
    uint8_t pad = 0x80;
    sha_update(s, &pad, 1);
    pad = 0;
    while (s->used != 56) sha_update(s, &pad, 1);
    uint8_t len[8];
    for (int i = 0; i < 8; i++) len[i] = (uint8_t)(bits >> (56 - 8 * i));
    sha_update(s, len, 8);
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 4; j++) out[4 * i + j] = (uint8_t)(s->h[i] >> (24 - 8 * j));
}

static void sha256(const uint8_t *p, size_t n, uint8_t out[32]) {
    sha_t s;
    sha_init(&s);
    sha_update(&s, p, n);
    sha_final(&s, out);
}

/* ---- small helpers ---- */
static uint32_t rd32(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }
static uint64_t rd64(const uint8_t *p) { return (uint64_t)rd32(p) | (uint64_t)rd32(p + 4) << 32; }
static float rdf(const uint8_t *p) {
    uint32_t u = rd32(p);
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* IEEE binary16 -> float (finite values; NaN/Inf come back as such) */
static float h2f(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023, u;
    if (e == 0) {
        if (!m) u = s;
        else {
            int k = 0;
            while (!(m & 0x400)) m <<= 1, k++;
            u = s | (uint32_t)(113 - k) << 23 | (m & 0x3ff) << 13;
        }
    } else if (e == 31) u = s | 0x7f800000u | m << 13;
    else u = s | (e + 112) << 23 | m << 13;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

#define HDR 256
#define NSEC 8
#define CHUNK_MAX 4096

struct qsel_lr {
    int V, D, K, nHot, nCold, chunkRows;
    double M, F, Cmax, Wmax, escale;
    const uint8_t *mu, *Q, *coef, *rho, *tau, *rowmap, *chunk, *hot;
    uint64_t cold_off, cold_len;
#ifdef _WIN32
    HANDLE f;
#else
    int fd;
#endif
};

static int read_at(const qsel_lr *lr, uint64_t off, void *dst, size_t n) {
#ifdef _WIN32
    uint8_t *p = dst;
    while (n) {
        DWORD want = n > (1u << 30) ? (1u << 30) : (DWORD)n, got = 0;
        OVERLAPPED ov;
        memset(&ov, 0, sizeof ov);
        ov.Offset = (DWORD)off, ov.OffsetHigh = (DWORD)(off >> 32);
        if (!ReadFile(lr->f, p, want, &got, &ov) || got == 0) return -1;
        p += got, n -= got, off += got;
    }
    return 0;
#else
    uint8_t *p = dst;
    while (n) {
        ssize_t got = pread(lr->fd, p, n, (off_t)off);
        if (got <= 0) return -1;
        p += got, n -= (size_t)got, off += (uint64_t)got;
    }
    return 0;
#endif
}

void qsel_lr_close(qsel_lr *lr) {
    if (!lr) return;
#ifdef _WIN32
    if (lr->f != INVALID_HANDLE_VALUE) CloseHandle(lr->f);
#else
    if (lr->fd >= 0) close(lr->fd);
#endif
    free(lr);
}

static int sec(const uint8_t *b, size_t len, int i, uint64_t want, const uint8_t **p) {
    uint64_t off = rd64(b + 96 + 16 * i), n = rd64(b + 96 + 16 * i + 8);
    if (n != want || off % 64 || off < HDR || off > len || n > len - off) return 0;
    *p = b + off;
    return 1;
}

int qsel_lr_open(qsel_lr **out, const uint8_t *b, size_t len, int V, int D, const char *path, uint64_t cold_off,
                 uint64_t cold_len) {
    *out = NULL;
    if (len < HDR || memcmp(b, "QLR1", 4) != 0 || rd32(b + 8) != 1) return QSEL_LR_EFORMAT;
    uint32_t bv = rd32(b + 12), bd = rd32(b + 16), bk = rd32(b + 20), nh = rd32(b + 24), nc = rd32(b + 28), cr = rd32(b + 32);
    if ((int)bv != V || (int)bd != D || bv == 0 || bk == 0 || bk > 256 || bk > bd || bd > 4096 || nh + (uint64_t)nc != bv ||
        cr == 0 || cr > CHUNK_MAX)
        return QSEL_LR_EFORMAT;
    qsel_lr *lr = calloc(1, sizeof *lr);
    if (!lr) return QSEL_LR_ENOMEM;
#ifdef _WIN32
    lr->f = INVALID_HANDLE_VALUE;
#else
    lr->fd = -1;
#endif
    lr->V = V, lr->D = D, lr->K = (int)bk, lr->nHot = (int)nh, lr->nCold = (int)nc, lr->chunkRows = (int)cr, lr->escale = 1;
    lr->M = rdf(b + 40), lr->F = rdf(b + 44), lr->Cmax = rdf(b + 48), lr->Wmax = rdf(b + 52);
    double g[4] = {lr->M, lr->F, lr->Cmax, lr->Wmax};
    for (int i = 0; i < 4; i++)
        if (!(g[i] >= 0) || !isfinite(g[i])) goto bad;
    uint64_t nchunks = ((uint64_t)nc + cr - 1) / cr, K = bk;
    if (!sec(b, len, 0, 4ull * (uint64_t)D, &lr->mu) || !sec(b, len, 1, 4ull * K * (uint64_t)D, &lr->Q) ||
        !sec(b, len, 2, 2ull * nc * K, &lr->coef) || !sec(b, len, 3, 2ull * nc, &lr->rho) || !sec(b, len, 4, 2ull * nc, &lr->tau) ||
        !sec(b, len, 5, 4ull * (uint64_t)V, &lr->rowmap) || !sec(b, len, 6, 32 * nchunks, &lr->chunk) ||
        !sec(b, len, 7, 2ull * nh * (uint64_t)D, &lr->hot))
        goto bad;
    if (cold_len != 2ull * nc * (uint64_t)D) goto bad;
    /* the row map must be a bijection onto hot 0..nHot-1 and cold 0..nCold-1 */
    {
        uint8_t *seenh = calloc((size_t)nh + 1, 1), *seenc = calloc((size_t)nc + 1, 1);
        int ok = seenh && seenc;
        for (int v = 0; ok && v < V; v++) {
            uint32_t m = rd32(lr->rowmap + 4 * (size_t)v);
            uint32_t i = m & 0x7fffffffu;
            uint8_t *seen = m >> 31 ? seenc : seenh;
            uint32_t lim = m >> 31 ? nc : nh;
            if (i >= lim || seen[i]) ok = 0;
            else seen[i] = 1;
        }
        free(seenh), free(seenc);
        if (!ok) goto bad;
    }
    /* coefficients, rho, tau are finite; coefficients' norm does not exceed Cmax (the bound uses it) */
    for (uint32_t c = 0; c < nc; c++) {
        double s = 0;
        for (uint32_t k = 0; k < bk; k++) {
            float x = h2f((uint16_t)(lr->coef[2 * ((size_t)c * bk + k)] | lr->coef[2 * ((size_t)c * bk + k) + 1] << 8));
            if (!isfinite(x)) goto bad;
            s += (double)x * x;
        }
        if (sqrt(s) > lr->Cmax * (1 + 1e-12)) goto bad;
        float r = h2f((uint16_t)(lr->rho[2 * c] | lr->rho[2 * c + 1] << 8)), t = h2f((uint16_t)(lr->tau[2 * c] | lr->tau[2 * c + 1] << 8));
        if (!isfinite(r) || !isfinite(t) || r < 0 || t < 0) goto bad;
    }
    lr->cold_off = cold_off, lr->cold_len = cold_len;
    if (nc) {
#ifdef _WIN32
        int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, NULL, 0);
        wchar_t *w = n > 0 ? malloc((size_t)n * sizeof *w) : NULL;
        if (!w) {
            qsel_lr_close(lr);
            return QSEL_LR_EIO;
        }
        MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, w, n);
        lr->f = CreateFileW(w, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, NULL, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, NULL);
        free(w);
        if (lr->f == INVALID_HANDLE_VALUE) {
            qsel_lr_close(lr);
            return QSEL_LR_EIO;
        }
#else
        lr->fd = open(path, O_RDONLY);
        if (lr->fd < 0) {
            qsel_lr_close(lr);
            return QSEL_LR_EIO;
        }
#ifdef F_NOCACHE
        fcntl(lr->fd, F_NOCACHE, 1);
#endif
#endif
        uint8_t probe;
        if (read_at(lr, cold_off + cold_len - 1, &probe, 1) != 0) { /* the file really holds the cold tail */
            qsel_lr_close(lr);
            return QSEL_LR_EIO;
        }
    }
    *out = lr;
    return QSEL_LR_OK;
bad:
    qsel_lr_close(lr);
    return QSEL_LR_EFORMAT;
}

int qsel_lr_ncold(const qsel_lr *lr) { return lr->nCold; }
int qsel_lr_nhot(const qsel_lr *lr) { return lr->nHot; }
int qsel_lr_cold_index(const qsel_lr *lr, int v) {
    if (v < 0 || v >= lr->V) return -2;
    uint32_t m = rd32(lr->rowmap + 4 * (size_t)v);
    return m >> 31 ? (int)(m & 0x7fffffffu) : -1;
}

#ifdef QSEL_TEST_HOOKS /* diagnostic counters (worker reports them); not compiled into release builds */
uint64_t qsel_lr_test_reads, qsel_lr_test_bytes;
#endif

/* Read cold rows c0..c0+n-1 (n >= 1) rounded out to whole chunks, verify every chunk, copy the wanted rows. */
int qsel_lr_read_cold(const qsel_lr *lr, int c0, int n, uint16_t *out) {
    if (c0 < 0 || n < 1 || c0 > lr->nCold || n > lr->nCold - c0) return QSEL_LR_EFORMAT;
    size_t D = (size_t)lr->D, rowb = 2 * D;
    int ch0 = c0 / lr->chunkRows, ch1 = (c0 + n - 1) / lr->chunkRows;
    int first = ch0 * lr->chunkRows, last = (ch1 + 1) * lr->chunkRows;
    if (last > lr->nCold) last = lr->nCold;
    size_t bytes = (size_t)(last - first) * rowb;
    uint8_t *buf = malloc(bytes);
    if (!buf) return QSEL_LR_ENOMEM;
#ifdef QSEL_TEST_HOOKS
    qsel_lr_test_reads++;
    qsel_lr_test_bytes += bytes;
#endif
    int rc = QSEL_LR_EIO;
    if (read_at(lr, lr->cold_off + (uint64_t)first * rowb, buf, bytes) != 0) goto done;
    for (int ch = ch0; ch <= ch1; ch++) {
        int a = ch * lr->chunkRows, z = a + lr->chunkRows < lr->nCold ? a + lr->chunkRows : lr->nCold;
        uint8_t d[32];
        sha256(buf + (size_t)(a - first) * rowb, (size_t)(z - a) * rowb, d);
        if (memcmp(d, lr->chunk + 32 * (size_t)ch, 32) != 0) goto done;
    }
    for (int i = 0; i < n; i++)
        for (size_t j = 0; j < D; j++) {
            const uint8_t *p = buf + (size_t)(c0 + i - first) * rowb + 2 * j;
            out[(size_t)i * D + j] = (uint16_t)(p[0] | p[1] << 8);
        }
    rc = QSEL_LR_OK;
done:
    free(buf);
    return rc;
}

int qsel_lr_row(const qsel_lr *lr, int v, uint16_t *out) {
    int c = qsel_lr_cold_index(lr, v);
    if (c == -2) return QSEL_LR_EFORMAT;
    if (c >= 0) return qsel_lr_read_cold(lr, c, 1, out);
    uint32_t i = rd32(lr->rowmap + 4 * (size_t)v);
    const uint8_t *p = lr->hot + 2 * (size_t)i * (size_t)lr->D;
    for (int j = 0; j < lr->D; j++) out[j] = (uint16_t)(p[2 * j] | p[2 * j + 1] << 8);
    return QSEL_LR_OK;
}

const uint16_t *qsel_lr_row_ptr(const qsel_lr *lr, int v, const uint16_t *cold_all) {
    uint32_t m = rd32(lr->rowmap + 4 * (size_t)v);
    if (m >> 31) return cold_all + (size_t)(m & 0x7fffffffu) * (size_t)lr->D;
    return (const uint16_t *)(const void *)(lr->hot + 2 * (size_t)m * (size_t)lr->D);
}

/* ---- bounds (lowrank-format.md §3) ---- */
#define UD 1.1102230246251565e-16   /* 2^-53 */
#define UF 5.9604644775390625e-08   /* 2^-24 */
static double gam(double n, double u) { return n * u / (1 - n * u); }

int qsel_lr_prepare(const qsel_lr *lr, const float *h, qsel_lr_ctx *ctx) {
    int D = lr->D, K = lr->K;
    double kap = gam(D, UD), up = 1 + 64 * UD;
    double *q = malloc(sizeof(double) * (size_t)K), *hp = malloc(sizeof(double) * (size_t)D);
    if (!q || !hp) {
        free(q), free(hp);
        return QSEL_LR_ENOMEM;
    }
    double hh = 0, mh = 0;
    for (int j = 0; j < D; j++) {
        if (!isfinite(h[j])) {
            free(q), free(hp);
            return QSEL_LR_EFORMAT;
        }
        hh += (double)h[j] * h[j];
        mh += (double)rdf(lr->mu + 4 * (size_t)j) * h[j];
        hp[j] = h[j];
    }
    double hn = sqrt(hh) * (1 + kap) * up, qq = 0;
    for (int k = 0; k < K; k++) {
        double s = 0;
        for (int j = 0; j < D; j++) s += (double)rdf(lr->Q + 4 * ((size_t)k * D + j)) * h[j];
        q[k] = s, qq += s * s;
    }
    for (int k = 0; k < K; k++)
        for (int j = 0; j < D; j++) hp[j] -= (double)rdf(lr->Q + 4 * ((size_t)k * D + j)) * q[k];
    double hpp = 0;
    for (int j = 0; j < D; j++) hpp += hp[j] * hp[j];
    double qhn = sqrt(qq), F = lr->F, M = lr->M, Cm = lr->Cmax;
    ctx->K = K, ctx->hn = hn, ctx->qhn = qhn, ctx->mh = mh;
    ctx->Hp = (sqrt(hpp) + kap * (2 * hn + F * qhn + F * F * hn)) * up;
    ctx->Qn = (qhn + kap * F * hn) * up;
    /* E_a without the u_d |a_v| term */
    ctx->Ea0 = (kap * M * hn + Cm * (kap * F * hn + UF * qhn) + gam(K, UF) * Cm * (1 + UF) * qhn) * up;
    for (int k = 0; k < K; k++) ctx->qt[k] = (float)q[k];
    free(q), free(hp);
    return QSEL_LR_OK;
}

void qsel_lr_cold_bound(const qsel_lr *lr, const qsel_lr_ctx *ctx, int c, float bias, float *lo, float *hi) {
    int K = lr->K;
    const uint8_t *cf = lr->coef + 2 * (size_t)c * K;
    float dot = 0;
    for (int k = 0; k < K; k++) dot += h2f((uint16_t)(cf[2 * k] | cf[2 * k + 1] << 8)) * ctx->qt[k];
    double a = ctx->mh + (double)dot;
    double rho = h2f((uint16_t)(lr->rho[2 * (size_t)c] | lr->rho[2 * (size_t)c + 1] << 8));
    double tau = h2f((uint16_t)(lr->tau[2 * (size_t)c] | lr->tau[2 * (size_t)c + 1] << 8));
    double up = 1 + 64 * UD, center = a + (double)bias;
    double Ea = ctx->Ea0 + UD * fabs(a);
    double eps = (ctx->Hp * rho + ctx->Qn * tau + Ea + gam(lr->D, UF) * ctx->hn * lr->Wmax * (1 + UF) + UF * fabs(center)) /
                 (1 - UF) * up * lr->escale;
    double l = center - eps, u = center + eps;
    float fl = (float)l, fh = (float)u;
    if ((double)fl > l) fl = nextafterf(fl, -INFINITY);
    if ((double)fh < u) fh = nextafterf(fh, INFINITY);
    *lo = fl, *hi = fh;
}

double qsel_lr_wmax(const qsel_lr *lr) { return lr->Wmax; }

void qsel_lr_set_eps_scale(qsel_lr *lr, double scale) { lr->escale = scale; }
