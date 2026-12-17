/* Host check for qsel_f16_to_f32. Writes one little-endian binary32 bit pattern
 * per binary16 input 0..65535. qsel_f16_ref.py is the bit reference.
 *
 * This file does not claim an AArch64 run. Build it on the host you are on.
 * On AArch64 the library body uses vcvt_f32_f16, so a signaling NaN may come
 * back quiet (binary32 bit 22 set). Every other pattern must match the scalar.
 */
#include "qsel_f16.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(float) == 4, "float is binary32");
_Static_assert(sizeof(uint16_t) == 2, "uint16_t is two bytes");

static uint32_t bits_of(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

static int expect_bits(uint16_t h, uint32_t want, int allow_quiet) {
    float f;
    uint32_t got;
    qsel_f16_to_f32(&h, &f, 1);
    got = bits_of(f);
    if (got == want) return 0;
    if (allow_quiet && got == (want | 0x00400000u)) return 0;
    fprintf(stderr, "half 0x%04x -> 0x%08x, wanted 0x%08x\n", h, got, want);
    return 1;
}

static int sentinels(void) {
    uint16_t src[7] = {0x0001, 0x03ff, 0x0400, 0x7bff, 0x7c00, 0x7c01, 0x8000};
    uint32_t raw[9];
    float *dst = (float *)(raw + 1);
    int i, bad = 0;
    raw[0] = 0xa5a5a5a5u;
    raw[8] = 0xa5a5a5a5u;
    qsel_f16_to_f32(NULL, NULL, 0);
    qsel_f16_to_f32(NULL, NULL, -1);
    qsel_f16_to_f32(src, dst, 7);
    if (raw[0] != 0xa5a5a5a5u || raw[8] != 0xa5a5a5a5u) {
        fprintf(stderr, "conversion wrote outside the destination\n");
        return 1;
    }
    for (i = 0; i < 7; i++) {
        float one;
        qsel_f16_to_f32(&src[i], &one, 1);
        if (bits_of(dst[i]) != bits_of(one)) {
            fprintf(stderr, "tail element %d disagrees with a single conversion\n", i);
            bad = 1;
        }
    }
    return bad;
}

int main(int argc, char **argv) {
    static uint16_t src[65536];
    static float dst[65536];
    FILE *out;
    int i, bad = 0;
    if (argc != 2) {
        fprintf(stderr, "usage: qsel_f16_test <bits.bin>\n");
        return 2;
    }
    bad |= expect_bits(0x0000, 0x00000000u, 0);
    bad |= expect_bits(0x8000, 0x80000000u, 0);
    bad |= expect_bits(0x3c00, 0x3f800000u, 0); /* 1 */
    bad |= expect_bits(0xbc00, 0xbf800000u, 0); /* -1 */
    bad |= expect_bits(0x4000, 0x40000000u, 0); /* 2 */
    bad |= expect_bits(0x7c00, 0x7f800000u, 0); /* +inf */
    bad |= expect_bits(0xfc00, 0xff800000u, 0); /* -inf */
    bad |= expect_bits(0x0001, 0x33800000u, 0); /* 2^-24 */
    bad |= expect_bits(0x0400, 0x38800000u, 0); /* 2^-14 */
    bad |= expect_bits(0x7bff, 0x477fe000u, 0); /* 65504 */
    bad |= expect_bits(0x7e00, 0x7fc00000u, 0); /* quiet NaN */
    bad |= expect_bits(0x7c01, 0x7f802000u, 1); /* signaling NaN, hardware may quiet it */
    bad |= sentinels();
    if (bad) return 1;

    for (i = 0; i < 65536; i++) src[i] = (uint16_t)i;
    qsel_f16_to_f32(src, dst, 65536);
    for (i = 0; i < 65536; i++) {
        float one;
        uint16_t h = (uint16_t)i;
        qsel_f16_to_f32(&h, &one, 1);
        uint32_t a = bits_of(dst[i]), b = bits_of(one);
        /* On AArch64 the batch uses vcvt_f32_f16, which quiets a signaling NaN, while a single value goes
         * through the scalar, which keeps it. That one-bit difference is expected (qsel_f16_ref.py checks it). */
        if (a != b && !((a ^ b) == 0x00400000u && (a & 0x7fc00000u) == 0x7fc00000u && (h & 0x7c00u) == 0x7c00u)) {
            fprintf(stderr, "batch disagrees at %d\n", i);
            return 1;
        }
    }
    out = fopen(argv[1], "wb");
    if (!out) {
        perror(argv[1]);
        return 1;
    }
    if (fwrite(dst, 4, 65536, out) != 65536) {
        fprintf(stderr, "short write\n");
        fclose(out);
        return 1;
    }
    if (fclose(out) != 0) return 1;
    return 0;
}
