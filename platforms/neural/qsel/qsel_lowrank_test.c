/* Tests of qsel_lowrank.c against a fixture written by the Go converter:
 *   go test ./internal/neural/qsel -run LowRankFixture   with QSEL_LR_FIXTURE=<dir>
 *   qsel_lowrank_test <dir>
 * Checks row read-back, the chunk hashes, damaged blobs, and that every cold logit computed by the exact f16
 * dot product (several accumulation orders, with and without FMA) lies inside the interval; the interval must
 * also be violated once the error is scaled to nothing, or the test could not fail. */
#include "qsel_lowrank.c"

#include <assert.h>
#include <stdio.h>

static uint8_t *slurp(const char *dir, const char *name, size_t *n) {
    char p[1024];
    snprintf(p, sizeof p, "%s/%s", dir, name);
    FILE *f = fopen(p, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", p);
        exit(2);
    }
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *b = malloc((size_t)len + 1);
    if (fread(b, 1, (size_t)len, f) != (size_t)len) exit(2);
    fclose(f);
    *n = (size_t)len;
    return b;
}

static float dot_order(const float *h, const float *w, int D, int order) {
    float s = 0;
    switch (order) {
    case 0: for (int j = 0; j < D; j++) s += h[j] * w[j]; break;
    case 1: for (int j = 0; j < D; j++) s = fmaf(h[j], w[j], s); break;
    case 2: for (int j = D - 1; j >= 0; j--) s += h[j] * w[j]; break;
    default: { /* 8 lanes with FMA, then a pairwise sum, like an AVX2 kernel */
        float l[8] = {0};
        for (int j = 0; j < D; j++) l[j & 7] = fmaf(h[j], w[j], l[j & 7]);
        s = ((l[0] + l[4]) + (l[2] + l[6])) + ((l[1] + l[5]) + (l[3] + l[7]));
    }
    }
    return s;
}

int main(int argc, char **argv) {
    assert(argc == 2);
    const char *dir = argv[1];
    size_t n;
    uint8_t *meta = slurp(dir, "meta.txt", &n);
    int V, D, K, nHot, nCold, N;
    meta[n] = 0;
    assert(sscanf((char *)meta, "%d %d %d %d %d %d", &V, &D, &K, &nHot, &nCold, &N) == 6);
    size_t blen, clen, hlen, blen2, wlen;
    uint8_t *blob = slurp(dir, "lrtab.bin", &blen), *cold = slurp(dir, "cold.bin", &clen);
    uint8_t *hb = slurp(dir, "h.f32", &hlen), *bb = slurp(dir, "bias.f32", &blen2), *wb = slurp(dir, "wfull.f16", &wlen);
    assert(hlen == (size_t)N * D * 4 && blen2 == (size_t)V * 4 && wlen == (size_t)V * D * 2 && clen == (size_t)nCold * D * 2);
    char coldpath[1024];
    snprintf(coldpath, sizeof coldpath, "%s/cold.bin", dir);

    qsel_lr *lr = NULL;
    assert(qsel_lr_open(&lr, blob, blen, V, D, coldpath, 0, clen) == QSEL_LR_OK);
    assert(qsel_lr_ncold(lr) == nCold && qsel_lr_nhot(lr) == nHot);

    /* every row reads back as the original f16 bits */
    uint16_t *row = malloc((size_t)D * 2);
    for (int v = 0; v < V; v++) {
        assert(qsel_lr_row(lr, v, row) == QSEL_LR_OK);
        for (int j = 0; j < D; j++) assert(row[j] == (uint16_t)(wb[2 * ((size_t)v * D + j)] | wb[2 * ((size_t)v * D + j) + 1] << 8));
    }
    uint16_t *all = malloc((size_t)nCold * D * 2);
    assert(qsel_lr_read_cold(lr, 0, nCold, all) == QSEL_LR_OK);
    assert(qsel_lr_read_cold(lr, nCold, 1, all) != QSEL_LR_OK && qsel_lr_read_cold(lr, 3, 0, all) != QSEL_LR_OK);

    /* intervals contain the exact logit, for four accumulation orders */
    float *h = malloc((size_t)D * 4), *w = malloc((size_t)D * 4);
    long checked = 0, viol0 = 0;
    double ratio = 0;
    for (int t = 0; t < N; t++) {
        for (int j = 0; j < D; j++) h[j] = rdf(hb + 4 * ((size_t)t * D + j));
        qsel_lr_ctx ctx;
        assert(qsel_lr_prepare(lr, h, &ctx) == QSEL_LR_OK);
        for (int v = 0; v < V; v++) {
            int c = qsel_lr_cold_index(lr, v);
            if (c < 0) continue;
            float b = rdf(bb + 4 * (size_t)v), lo, hi;
            qsel_lr_cold_bound(lr, &ctx, c, b, &lo, &hi);
            assert(lo <= hi);
            for (int j = 0; j < D; j++) w[j] = h2f((uint16_t)(wb[2 * ((size_t)v * D + j)] | wb[2 * ((size_t)v * D + j) + 1] << 8));
            for (int o = 0; o < 4; o++) {
                float x = dot_order(h, w, D, o) + b;
                if (!(x >= lo && x <= hi)) {
                    fprintf(stderr, "t=%d v=%d order=%d: x=%.9g outside [%.9g, %.9g]\n", t, v, o, x, lo, hi);
                    return 1;
                }
                checked++;
            }
            double x = 0;
            for (int j = 0; j < D; j++) x += (double)h[j] * w[j];
            /* the rounding terms on their own (the residual term would swamp them in the interval above):
             * (1) the float path's a_v against a_v in exact-ish double, within E_a;
             * (2) the float dot product of the base kernel against the double one, within gamma_D |h| Wmax */
            {
                const uint8_t *cf = lr->coef + 2 * (size_t)c * K;
                double qd[256], ad = 0, mud = 0;
                for (int k = 0; k < K; k++) {
                    qd[k] = 0;
                    for (int j = 0; j < D; j++) qd[k] += (double)rdf(lr->Q + 4 * ((size_t)k * D + j)) * h[j];
                    ad += (double)h2f((uint16_t)(cf[2 * k] | cf[2 * k + 1] << 8)) * qd[k];
                }
                for (int j = 0; j < D; j++) mud += (double)rdf(lr->mu + 4 * (size_t)j) * h[j];
                float dotf = 0;
                for (int k = 0; k < K; k++) dotf += h2f((uint16_t)(cf[2 * k] | cf[2 * k + 1] << 8)) * ctx.qt[k];
                double af = ctx.mh + (double)dotf, ae = mud + ad;
                assert(fabs(af - ae) <= ctx.Ea0 + UD * fabs(af));
                for (int o = 0; o < 4; o++)
                    assert(fabs((double)dot_order(h, w, D, o) - x) <= gam(D, UF) * ctx.hn * lr->Wmax * (1 + UF));
            }
            x += b;
            ratio += fabs(x) > 0 ? (hi - lo) / (fabs(x) + 1) : 0;
            /* the same row with the error scaled away: must be caught */
            qsel_lr_set_eps_scale(lr, 0.0);
            float l0, h0;
            qsel_lr_cold_bound(lr, &ctx, c, b, &l0, &h0);
            qsel_lr_set_eps_scale(lr, 1.0);
            if (x < l0 || x > h0) viol0++;
        }
    }
    printf("intervals hold: %ld checks; mean width/(|x|+1) = %.4g; eps=0 violated on %ld rows (must be > 0)\n", checked,
           ratio / (double)(checked / 4), viol0);
    assert(viol0 > 0);

    /* a damaged cold file: flip one byte, the chunk holding it fails, the others read */
    {
        char bad[1024];
        snprintf(bad, sizeof bad, "%s/cold_bad.bin", dir);
        FILE *f = fopen(bad, "wb");
        cold[(size_t)5 * D * 2 + 7] ^= 0x10; /* a byte of cold row 5 */
        fwrite(cold, 1, clen, f);
        fclose(f);
        qsel_lr *b = NULL;
        assert(qsel_lr_open(&b, blob, blen, V, D, bad, 0, clen) == QSEL_LR_OK);
        uint16_t *r1 = malloc((size_t)D * 2);
        assert(qsel_lr_read_cold(b, 5, 1, r1) == QSEL_LR_EIO);  /* its chunk fails */
        assert(qsel_lr_read_cold(b, 0, 8, r1 = realloc(r1, (size_t)8 * D * 2)) == QSEL_LR_EIO);
        assert(qsel_lr_read_cold(b, 16, 1, r1) == QSEL_LR_OK);  /* another chunk is fine */
        assert(qsel_lr_read_cold(b, 8, 8, r1) == QSEL_LR_OK);
        qsel_lr_close(b);
        remove(bad);
        free(r1);
    }
    /* damaged blobs are refused */
    {
        qsel_lr *b = NULL;
        assert(qsel_lr_open(&b, blob, blen - 64, V, D, coldpath, 0, clen) == QSEL_LR_EFORMAT);
        assert(qsel_lr_open(&b, blob, blen, V + 1, D, coldpath, 0, clen) == QSEL_LR_EFORMAT);
        assert(qsel_lr_open(&b, blob, blen, V, D, coldpath, 0, clen - 2) == QSEL_LR_EFORMAT);
        assert(qsel_lr_open(&b, blob, blen, V, D, "/no/such/cold", 0, clen) == QSEL_LR_EIO);
        uint8_t *dmg = malloc(blen);
        memcpy(dmg, blob, blen);
        uint64_t rm = rd64(dmg + 96 + 16 * 5);
        dmg[rm] = dmg[rm + 4], dmg[rm + 1] = dmg[rm + 5], dmg[rm + 2] = dmg[rm + 6], dmg[rm + 3] = dmg[rm + 7]; /* row 0 := row 1's slot */
        assert(qsel_lr_open(&b, dmg, blen, V, D, coldpath, 0, clen) == QSEL_LR_EFORMAT);
        memcpy(dmg, blob, blen);
        dmg[0] = 'X';
        assert(qsel_lr_open(&b, dmg, blen, V, D, coldpath, 0, clen) == QSEL_LR_EFORMAT);
        memcpy(dmg, blob, blen);
        dmg[40 + 3] = 0xff, dmg[40 + 2] = 0xff; /* M becomes NaN/huge */
        assert(qsel_lr_open(&b, dmg, blen, V, D, coldpath, 0, clen) == QSEL_LR_EFORMAT);
        free(dmg);
    }
    /* SHA-256 known answer */
    {
        uint8_t d[32];
        sha256((const uint8_t *)"abc", 3, d);
        assert(d[0] == 0xba && d[1] == 0x78 && d[31] == 0xad);
    }
    qsel_lr_close(lr);
    puts("qsel_lowrank_test ok");
    return 0;
}
