/* libFuzzer entry point: the bytes are a qsel model file. The header CRC is recomputed first, so the fuzzer reaches
 * the tensor table and the format checks instead of stopping at the CRC.
 *
 *   clang -fsanitize=fuzzer,address,undefined qsel_open_fuzz.c qsel.c ... (all variants) -o qsel_open_fuzz
 *   qsel_open_fuzz corpus_dir -max_total_time=60 -rss_limit_mb=2048
 *
 * The file goes to $QSEL_FUZZ_TMP (default the current directory). Seed the corpus with small models
 * (qsel_test.py's build(), any weight format). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "qsel.h"

static uint32_t crc32_ieee(const uint8_t *p, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; i++) {
        c ^= p[i];
        for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return ~c;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (size < 64 || size > (4u << 20)) return 0;
    uint8_t *b = malloc(size);
    if (!b) return 0;
    memcpy(b, data, size);
    uint32_t hbytes;
    memcpy(&hbytes, b + 12, 4);
    if (hbytes >= 20 && hbytes <= size) {
        uint32_t crc;
        memset(b + 16, 0, 4);
        crc = crc32_ieee(b, hbytes);
        memcpy(b + 16, &crc, 4);
    }
    const char *dir = getenv("QSEL_FUZZ_TMP");
    char path[512];
    snprintf(path, sizeof path, "%s/fuzz-%lu.qsel", dir ? dir : ".", (unsigned long)(uintptr_t)b & 0xffff);
    FILE *f = fopen(path, "wb");
    if (f) {
        fwrite(b, 1, size, f);
        fclose(f);
        qsel_model *m = NULL;
        if (qsel_open(path, NULL, 1, &m) == 0) qsel_close(m);
        remove(path);
    }
    free(b);
    return 0;
}
