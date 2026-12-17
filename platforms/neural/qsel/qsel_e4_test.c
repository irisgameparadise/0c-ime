/* Host check for qsel_e4_row. Reads a list of rows and writes binary32 bits.
 * qsel_e4_ref.py is the bit reference. This file does not claim an AArch64 run.
 *
 * Record: uint32 k, uint32 nbytes, then nbytes of row data, little-endian.
 * k is the number of floats. Output is the concatenation of those floats.
 * A guard word on each side of the destination must stay put.
 */
#include "qsel_e4.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(float) == 4, "float is binary32");

static uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

int main(int argc, char **argv) {
    FILE *in, *out;
    uint8_t *file;
    long len, at;
    int rows = 0;
    if (argc != 3) {
        fprintf(stderr, "usage: qsel_e4_test <rows.bin> <bits.bin>\n");
        return 2;
    }
    in = fopen(argv[1], "rb");
    if (!in) { perror(argv[1]); return 1; }
    if (fseek(in, 0, SEEK_END) != 0) return 1;
    len = ftell(in);
    if (len < 0) return 1;
    if (fseek(in, 0, SEEK_SET) != 0) return 1;
    file = (uint8_t *)malloc((size_t)len);
    if (!file) return 1;
    if (len > 0 && fread(file, 1, (size_t)len, in) != (size_t)len) {
        fprintf(stderr, "short read\n");
        return 1;
    }
    fclose(in);
    out = fopen(argv[2], "wb");
    if (!out) { perror(argv[2]); return 1; }
    at = 0;
    while (at + 8 <= len) {
        uint32_t k = rd_u32(file + at);
        uint32_t n = rd_u32(file + at + 4);
        float *buf;
        uint32_t *guard;
        uint32_t i;
        at += 8;
        if (k > 8192 || n > (1u << 20) || at + (long)n > len) {
            fprintf(stderr, "bad record k=%u n=%u\n", k, n);
            return 1;
        }
        buf = (float *)malloc(((size_t)k + 2) * sizeof(float));
        if (!buf) return 1;
        guard = (uint32_t *)buf;
        guard[0] = 0xa5a5a5a5u;
        guard[k + 1] = 0xa5a5a5a5u;
        for (i = 0; i < k; i++) guard[1 + i] = 0x7fc00000u;
        qsel_e4_row(file + at, file + at + n, (int)k, buf + 1);
        if (guard[0] != 0xa5a5a5a5u || guard[k + 1] != 0xa5a5a5a5u) {
            fprintf(stderr, "row %d wrote outside the destination\n", rows);
            return 1;
        }
        if (fwrite(buf + 1, 4, k, out) != k) {
            fprintf(stderr, "short write\n");
            return 1;
        }
        free(buf);
        at += (long)n;
        rows++;
    }
    if (at != len) {
        fprintf(stderr, "trailing %ld bytes\n", len - at);
        return 1;
    }
    if (fclose(out) != 0) return 1;
    free(file);
    return 0;
}
