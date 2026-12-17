/* Measured constants of the build's own vector exp (vexp8 for AVX2, vexpq for NEON), one entry per kernel build
 * (qsel_cert_consts.c prints the lines; see lowrank-format.md).  An entry applies only if the signature computed
 * at run time from this build's vector exp on 4096 fixed inputs equals the recorded one, i.e. the code that was
 * measured is the code that runs; otherwise intervals are not certified (qsel_score_bounds answers (-inf, +inf)).
 * Builds without a vector exp (base, plain C on x86) need no entry.
 *   theta_exp   max relative error of the vector exp over d in [-87.3, 0] (the only column the run time uses)
 *   theta_expf, e_logf   measured for the build that printed the line; not used: the libm bounds are the 1 ulp
 *               constants CERT_THETA_EXPF and CERT_E_LOGF in qsel.c, checked at start-up on fixed samples. */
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
    /* AVX2 build (x86-64, gcc/MinGW, and the Ubuntu runners) */
    {"avx2", 0xe5da739f90f204b6ull, 8.399328e-08, 5.959911e-08, 4.791486e-07, "measured"},
    /* AArch64 build: no QSEL_VARIANT, so the name is "plain"; the NEON vexpq gives the same outputs as vexp8 */
    {"plain", 0xe5da739f90f204b6ull, 8.399328e-08, 5.959911e-08, 4.791486e-07, "measured on ubuntu-24.04-arm (neon)"},
    {"", 0, 0, 0, 0, ""},
};
#endif
