/* x86 only: compare the scalar widening with F16C _mm256_cvtph_ps.
 * Not built on AArch64. Not a substitute for the Python bit reference.
 * Compile with AVX2 and F16C (-mavx2 -mf16c, or MSVC /arch:AVX2).
 */
#include "qsel_f16.h"

#include <immintrin.h>
#include <stdio.h>
#include <string.h>

_Static_assert(sizeof(float) == 4, "float is binary32");

static uint32_t bits_of(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

static int signaling(uint16_t h) {
    unsigned exp = (h >> 10) & 31u;
    unsigned man = h & 1023u;
    return exp == 31u && man != 0 && (man & 0x200u) == 0;
}

int main(void) {
    int non_nan = 0, qnan = 0, snan = 0, snan_quiet = 0, snan_other = 0;
    int i;
    for (i = 0; i < 65536; i += 8) {
        uint16_t h[8];
        float hw[8], sc;
        __m128i in;
        __m256 out;
        int j;
        for (j = 0; j < 8; j++) h[j] = (uint16_t)(i + j);
        memcpy(&in, h, sizeof in);
        out = _mm256_cvtph_ps(in);
        _mm256_storeu_ps(hw, out);
        for (j = 0; j < 8; j++) {
            uint16_t half = h[j];
            uint32_t got, want;
            sc = qsel_f16_to_f32_scalar(half);
            got = bits_of(hw[j]);
            want = bits_of(sc);
            if (!signaling(half)) {
                if (got != want) {
                    if (((half >> 10) & 31u) == 31u && (half & 1023u) != 0) qnan++;
                    else non_nan++;
                    if (non_nan + qnan <= 8)
                        fprintf(stderr, "f16c half 0x%04x hardware 0x%08x scalar 0x%08x\n", half, got, want);
                }
            } else {
                snan++;
                if (got == (want | 0x00400000u)) snan_quiet++;
                else snan_other++;
            }
        }
    }
    printf("f16c non_nan_mismatch=%d\n", non_nan);
    printf("f16c qnan_mismatch=%d\n", qnan);
    printf("f16c snan=%d\n", snan);
    printf("f16c snan_quiet_bit=%d\n", snan_quiet);
    printf("f16c snan_other=%d\n", snan_other);
    return (non_nan || qnan || snan_other) ? 1 : 0;
}
