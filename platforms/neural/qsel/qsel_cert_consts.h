/* Measured constants of the exp and log used by the scoring kernels, one entry per kernel build
 * (qsel_cert_consts.c produces the lines; see lowrank-format.md).  An entry applies only if the signature
 * computed at run time from this build's exp/expf/logf on 4096 fixed inputs equals the recorded one;
 * otherwise intervals are not certified (qsel_score_bounds then answers (-inf, +inf)).
 *   theta_exp   max relative error of exp over d in [-87.3, 0] for the kernel's exp (vector or libm tail)
 *   theta_expf  the same for libm expf (merge step)
 *   e_logf      max absolute error of logf over [0.99, 1.01 * vocabulary] */
#ifndef QSEL_CERT_CONSTS_H
#define QSEL_CERT_CONSTS_H
#include <stdint.h>

typedef struct {
    const char *variant;
    uint64_t signature;
    double theta_exp, theta_expf, e_logf;
    const char *note;
} qsel_cert_entry;

static const qsel_cert_entry qsel_cert_table[] = {
    /* x86-64, gcc 16.1.0 (MinGW-w64, msvcrt libm), -O3, and Ubuntu 24.04 gcc/glibc x86-64 and aarch64 (CI runners), -O3,
     * measured by qsel_cert_consts.c.  The signature does not tell these libms apart (the 4096 fixed inputs give the same
     * values), but their logf error differs (4.768e-07 on msvcrt, 4.791e-07 on glibc); every entry therefore carries the
     * largest e_logf measured on any of them, which is safe for each. */
    {"base", 0x280676048db6ea2full, 5.959911e-08, 5.959911e-08, 4.791486e-07, "measured"},
    {"avx2", 0x99c5f368ed9e6ec2ull, 8.399328e-08, 5.959911e-08, 4.791486e-07, "measured"},
    {"plain", 0x99c5f368ed9e6ec2ull, 8.399328e-08, 5.959911e-08, 4.791486e-07, "measured"},
    {"", 0, 0, 0, 0, ""},
};
#endif
