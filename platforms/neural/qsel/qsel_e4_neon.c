/* Translation unit for an AArch64 cross compile of qsel_e4_row. Not executed.
 * clang --target=aarch64-linux-gnu -O2 -std=c11 -S qsel_e4_neon.c
 * The assembly must contain fcvtl (binary16 block), scvtf (codes to binary32)
 * and fmul (scale). That is not an AArch64 run.
 */
#include "qsel_e4.h"

void qsel_e4_neon_sink(const uint8_t *p, const uint8_t *end, int k, float *o) {
    qsel_e4_row(p, end, k, o);
}
