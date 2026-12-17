/* E4B11 (dtype 5) row decode. One block is 64 weights.
 * Byte 0 is the width w (2..12 or 16). w < 16 is a binary16 scale plus 64
 * little-endian w-bit codes; the value is (c - L) * scale in binary32, with
 * L = 2^(w-1) - 1. w == 16 is 64 binary16 values and no scale.
 * |c - L| <= 2047 and the scale widens from binary16, so the product is exact
 * in binary32. The scalar product and the AArch64 vcvtq_f32_s32 + vmulq_n_f32
 * product match bit for bit on every legal block.
 * A bad file (illegal width, a block that would run past the row, a code above
 * 2L, a non-finite scale) does not read past end. That block becomes 0 and
 * later blocks of the row are not decoded.
 * w == 16 uses qsel_f16_to_f32, except an AVX2 translation unit (QSEL_F16C)
 * keeps h2f_n so F16C stays on that build. Finite values match either way.
 * A signaling NaN in a w == 16 block is kept by the scalar path and quieted
 * by F16C and by AArch64 vcvt (binary32 bit 22). Scales that are NaN or Inf
 * are rejected from the binary16 exponent, before the convert.
 */
#ifndef QSEL_E4_H
#define QSEL_E4_H
#include "qsel_f16.h"
#include <stdint.h>

static inline void qsel_e4_zero(float *o, int n) {
    int i;
    for (i = 0; i < n; i++) o[i] = 0.f;
}

static inline uint16_t qsel_e4_u16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline void qsel_e4_row(const uint8_t *p, const uint8_t *end, int k, float *o) {
    int g = 0;
    int nblk = k / 64;
    for (; g < nblk; g++, o += 64) {
        int w, i;
        if (p >= end) break;
        w = *p++;
        if (w == 16) {
            uint16_t t[64];
            if (end - p < 128) { p = end; break; }
            for (i = 0; i < 64; i++) t[i] = qsel_e4_u16(p + 2 * i);
#if defined(QSEL_F16C) && QSEL_F16C
            h2f_n(t, o, 64);
#else
            qsel_f16_to_f32(t, o, 64);
#endif
            p += 128;
            continue;
        }
        if (w < 2 || w > 12 || end - p < 2 + 8 * w) { p = end; break; }
        {
            uint16_t sh = qsel_e4_u16(p);
            float s;
            int L, nb, bad;
            uint32_t mask;
            uint64_t acc;
            p += 2;
            if ((sh & 0x7c00u) == 0x7c00u) { p = end; break; }
            s = qsel_f16_to_f32_scalar(sh);
            L = (1 << (w - 1)) - 1;
            mask = (1u << w) - 1u;
            acc = 0;
            nb = 0;
            bad = 0;
#if defined(__aarch64__)
            {
                int16_t dlt[64];
                for (i = 0; i < 64; i++) {
                    int c;
                    while (nb < w) { acc |= (uint64_t)*p++ << nb; nb += 8; }
                    c = (int)(acc & mask);
                    acc >>= w;
                    nb -= w;
                    bad |= c > 2 * L;
                    dlt[i] = (int16_t)(c - L);
                }
                if (bad) { qsel_e4_zero(o, 64); p = end; g++; o += 64; break; }
                for (i = 0; i < 64; i += 4) {
                    int32x4_t iv = vmovl_s16(vld1_s16(dlt + i));
                    vst1q_f32(o + i, vmulq_n_f32(vcvtq_f32_s32(iv), s));
                }
            }
#else
            for (i = 0; i < 64; i++) {
                int c;
                while (nb < w) { acc |= (uint64_t)*p++ << nb; nb += 8; }
                c = (int)(acc & mask);
                acc >>= w;
                nb -= w;
                bad |= c > 2 * L;
                o[i] = (float)(c - L) * s;
            }
            if (bad) { qsel_e4_zero(o, 64); p = end; g++; o += 64; break; }
#endif
        }
    }
    if (g < nblk) qsel_e4_zero(o, k - g * 64);
}
#endif
