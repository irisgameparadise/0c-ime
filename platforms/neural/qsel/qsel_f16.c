#include "qsel_f16.h"

#if defined(__aarch64__)
#include <arm_neon.h>

void qsel_f16_to_f32(const uint16_t *src, float *dst, int n) {
    int i = 0;
    if (n <= 0) return;
    for (; i + 4 <= n; i += 4) {
        float16x4_t h = vreinterpret_f16_u16(vld1_u16(src + i));
        vst1q_f32(dst + i, vcvt_f32_f16(h));
    }
    for (; i < n; i++) dst[i] = qsel_f16_to_f32_scalar(src[i]);
}
#else
void qsel_f16_to_f32(const uint16_t *src, float *dst, int n) {
    int i;
    if (n <= 0) return;
    for (i = 0; i < n; i++) dst[i] = qsel_f16_to_f32_scalar(src[i]);
}
#endif
