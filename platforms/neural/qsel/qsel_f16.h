/* IEEE binary16 to binary32 for weight loads.
 *
 * Finite values, both zeros and both infinities widen exactly (no rounding).
 * A NaN keeps its payload in the high 10 bits of the binary32 significand and
 * leaves the low 13 bits clear. Signaling NaNs stay signaling in this scalar
 * function. F16C and AArch64 FCVT match it on every other pattern; they quiet a
 * signaling NaN by setting binary32 bit 22 and changing nothing else.
 *
 * qsel_f16_to_f32 is the bulk entry. On AArch64 it converts four values at a
 * time with vcvt_f32_f16 and finishes the tail here. On every other target it
 * is only this scalar, including the x86 build that does not use F16C (F16C
 * belongs to the AVX2 weight path).
 */
#ifndef QSEL_F16_H
#define QSEL_F16_H

#include <stdint.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

static inline float qsel_f16_to_f32_scalar(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 31u;
    uint32_t man = h & 1023u;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            /* subnormal: man * 2^-24, normalized into a binary32 finite value */
            int biased = 113;
            while ((man & 0x400u) == 0) {
                man <<= 1;
                biased--;
            }
            man &= 1023u;
            bits = sign | ((uint32_t)biased << 23) | (man << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    }
    union {
        uint32_t u;
        float f;
    } out;
    out.u = bits;
    return out.f;
}

/* n < 0 is treated as an empty conversion. n == 0 does not read src or dst.
 * For n > 0, src is 2-byte aligned and dst is 4-byte aligned.
 * The x86 AVX2 path does not call this; it uses F16C and this scalar for a tail. */
static inline void qsel_f16_to_f32(const uint16_t *src, float *dst, int n) {
    int i = 0;
    if (n <= 0) return;
#if defined(__aarch64__)
    for (; i + 4 <= n; i += 4) {
        float16x4_t h = vreinterpret_f16_u16(vld1_u16(src + i));
        vst1q_f32(dst + i, vcvt_f32_f16(h));
    }
#endif
    for (; i < n; i++) dst[i] = qsel_f16_to_f32_scalar(src[i]);
}

#endif
