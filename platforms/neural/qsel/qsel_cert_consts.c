/* Measure the constants in qsel_cert_consts.h for one build of the kernels.  It includes qsel.c, so it sees the
 * very exp/expf/logf the scoring uses, built with the flags of the variant being measured:
 *   cc -O3 -std=c11 -DQSEL_VARIANT=base qsel_cert_consts.c -o cc_base -lm -lpthread
 *   cc -O3 -std=c11 -mavx2 -mfma -mf16c -DQSEL_VARIANT=avx2 qsel_cert_consts.c -o cc_avx2 -lm -lpthread
 * and paste the line it prints into qsel_cert_table.  About 3e9 evaluations: a minute or two.
 * theta_exp  exp over every float d in [-87.3, 0] (relative error against double exp, plus double's own error),
 *            for the vector exp if the variant has one and for libm expf (tail elements); values below -87.3 are
 *            checked to be finite, non-negative and at most 2e-38 (they are clamped to exp(-87.3));
 * theta_expf libm expf over the same domain;
 * e_logf     logf over every float in [0.5, 65536] (absolute error against double log, plus its own error). */
#include "qsel.c"

#include <stdio.h>

int main(void) {
    const double dexp_err = 2.3e-16, dlog_err = 2.3e-16;
    double th_vec = 0, th_exp = 0, e_log = 0;
    uint32_t lim = 0xC2AE999Au; /* -87.3f */
    float f;
    memcpy(&f, &lim, 4);
    if (f > -87.29f || f < -87.31f) return 2;
    (void)th_vec;
#if QSEL_AVX2 || QSEL_NEON
    {
        float one[8], r[8];
        for (int l = 0; l < 8; l++) one[l] = 0;
#if QSEL_AVX2
        _mm256_storeu_ps(r, vexp8(_mm256_loadu_ps(one)));
#else
        vst1q_f32(r, vexpq(vld1q_f32(one)));
#endif
        if (r[0] != 1.0f) {
            fprintf(stderr, "vector exp(0) = %.9g, not exactly 1\n", r[0]);
            return 3;
        }
    }
#endif
    for (uint32_t b = 0x80000000u; b <= lim; b += 8) {
        float d[8], y[8];
        for (int l = 0; l < 8; l++) {
            uint32_t bb = b + (uint32_t)l <= lim ? b + (uint32_t)l : lim;
            memcpy(&d[l], &bb, 4);
            y[l] = 0;
        }
#if QSEL_AVX2
        _mm256_storeu_ps(y, vexp8(_mm256_loadu_ps(d)));
#elif QSEL_NEON
        for (int l = 0; l < 8; l += 4) vst1q_f32(y + l, vexpq(vld1q_f32(d + l)));
#endif
        for (int l = 0; l < 8; l++) {
            double want = exp((double)d[l]);
#if QSEL_AVX2 || QSEL_NEON
            double e = fabs((double)y[l] / want - 1);
            if (e > th_vec) th_vec = e;
#endif
            double e2 = fabs((double)expf(d[l]) / want - 1);
            if (e2 > th_exp) th_exp = e2;
        }
    }
    /* below -87.3: clamped */
    double worst_low = 0;
    for (uint32_t b = lim + 1; b <= 0xFF800000u; b += 8) {
        float d[8], y[8];
        for (int l = 0; l < 8; l++) {
            uint32_t bb = b + (uint32_t)l <= 0xFF800000u ? b + (uint32_t)l : 0xFF800000u;
            memcpy(&d[l], &bb, 4);
            y[l] = expf(d[l]);
        }
#if QSEL_AVX2
        float yv[8];
        _mm256_storeu_ps(yv, vexp8(_mm256_loadu_ps(d)));
        for (int l = 0; l < 8; l++) y[l] = fmaxf(y[l], yv[l]);
        for (int l = 0; l < 8; l++)
            if (!(yv[l] >= 0 && yv[l] <= 2e-38f)) {
                fprintf(stderr, "vector exp(%.9g) = %.9g out of range\n", d[l], yv[l]);
                return 4;
            }
#endif
        for (int l = 0; l < 8; l++) {
            if (!(y[l] >= 0 && y[l] <= 2e-38f)) {
                fprintf(stderr, "exp(%.9g) = %.9g out of range\n", d[l], y[l]);
                return 4;
            }
            if (y[l] > worst_low) worst_low = y[l];
        }
    }
    uint32_t lo = 0x3F000000u /* 0.5 */, hi = 0x47800000u /* 65536 */;
    for (uint32_t b = lo; b <= hi; b++) {
        float x;
        memcpy(&x, &b, 4);
        double e = fabs((double)logf(x) - log((double)x));
        if (e > e_log) e_log = e;
    }
#if QSEL_AVX2 || QSEL_NEON
    double tx = th_vec > th_exp ? th_vec : th_exp;
#else
    double tx = th_exp;
#endif
    printf("/* below -87.3 the largest value is %.3g */\n", worst_low);
    printf("    {\"%s\", 0x%016llxull, %.6e, %.6e, %.6e, \"measured\"},\n", QSEL_VARIANT_NAME, (unsigned long long)cert_signature(),
           tx + dexp_err, th_exp + dexp_err, e_log + dlog_err * 12);
    return 0;
}
