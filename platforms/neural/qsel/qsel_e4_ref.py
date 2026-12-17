"""E4B11 的 Python 參考：把整數碼與 f16 尺度打包成 qsel 的 dtype 5，以及解回 fp32。

一列是 cols/64 個塊。每塊：1 位元組位寬 w（2..12 或 16）；w < 16 時接 2 位元組 f16 尺度與 64 個 w 位元的碼
（由低位元起連續），值＝(碼 − L) × 尺度，L＝2^(w−1)−1；w＝16 時接 64 個原樣的 f16。
"""
import numpy as np


def encode_row(q, sc, bits, fp):
    """q：(cols,) 整數碼，已減去偏移（±L）；sc：(cols/64,) f16 尺度；bits：(cols/64,) 位寬；fp：(cols,) f16（只用於 w＝16）。"""
    out = bytearray()
    for g in range(len(bits)):
        w = int(bits[g])
        out.append(w)
        if w == 16:
            out += np.asarray(fp[g * 64:(g + 1) * 64], '<f2').tobytes()
            continue
        L = (1 << (w - 1)) - 1
        out += np.asarray(sc[g], '<f2').tobytes()
        c = np.asarray(q[g * 64:(g + 1) * 64], np.int64) + L
        assert c.min() >= 0 and c.max() <= 2 * L
        acc = 0
        for i, v in enumerate(c):
            acc |= int(v) << (i * w)
        out += acc.to_bytes(8 * w, 'little')
    return bytes(out)


def encode(q, sc, bits, fp):
    """→ (資料位元組, 列偏移 u32[rows+1])。"""
    parts, off = [], [0]
    for r in range(q.shape[0]):
        b = encode_row(q[r], sc[r], bits[r], fp[r])
        parts.append(b)
        off.append(off[-1] + len(b))
    return b''.join(parts), np.array(off, '<u4')


def decode(data, off, cols):
    out = np.zeros((len(off) - 1, cols), np.float32)
    for r in range(len(off) - 1):
        buf, p = data[off[r]:off[r + 1]], 0
        for g in range(cols // 64):
            w = buf[p]
            p += 1
            if w == 16:
                out[r, g * 64:(g + 1) * 64] = np.frombuffer(buf[p:p + 128], '<f2').astype(np.float32)
                p += 128
                continue
            s = np.frombuffer(buf[p:p + 2], '<f2')[0].astype(np.float32)
            p += 2
            acc = int.from_bytes(buf[p:p + 8 * w], 'little')
            p += 8 * w
            L, m = (1 << (w - 1)) - 1, (1 << w) - 1
            c = np.array([(acc >> (i * w)) & m for i in range(64)], np.int64)
            out[r, g * 64:(g + 1) * 64] = (c - L).astype(np.float32) * s
    return out


def random_matrix(rng, rows, cols, scale):
    """隨機的合法 E4B11 矩陣：每塊隨機位寬、尺度、碼。→ (q, sc, bits, fp)。"""
    nb = cols // 64
    bits = rng.choice([2, 3, 5, 8, 9, 11, 11, 11, 12, 16], size=(rows, nb))
    q = np.zeros((rows, cols), np.int64)
    fp = np.zeros((rows, cols), np.float16)
    sc = np.zeros((rows, nb), np.float16)
    for r in range(rows):
        for g in range(nb):
            w, sl = int(bits[r, g]), slice(g * 64, g * 64 + 64)
            if w == 16:
                fp[r, sl] = np.float16(rng.standard_normal(64) * scale)
            else:
                L = (1 << (w - 1)) - 1
                q[r, sl] = rng.integers(-L, L + 1, 64)
                sc[r, g] = np.float16(scale * 3 / L * rng.uniform(0.5, 1.0))
    return q, sc, bits, fp


def _host_check(argv):
    """Compare qsel_e4_test (the plain-C body, or NEON when built on AArch64) with this reference.

    A signaling NaN in a w == 16 block may keep its payload or be quieted by setting binary32 bit 22.
    Cross compile only, not an AArch64 run:

      clang --target=aarch64-linux-gnu -O2 -std=c11 -S -o qsel_e4.s qsel_e4_neon.c

    qsel_e4.s must contain fcvtl, scvtf and fmul. Pass it as --neon-asm.
    """
    import argparse
    import struct
    import subprocess
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from qsel_f16_ref import ref_bits

    def pack_codes(codes, w):
        acc = 0
        for i, c in enumerate(codes):
            acc |= int(c) << (i * w)
        return acc.to_bytes(8 * w, 'little')

    def block_packed(w, scale_h, codes):
        return bytes([w]) + struct.pack('<H', scale_h) + pack_codes(codes, w)

    def block_f16(halves):
        return bytes([16]) + struct.pack('<64H', *halves)

    def expect_packed(w, scale_h, codes):
        L = (1 << (w - 1)) - 1
        s = np.array([ref_bits(scale_h)], np.uint32).view(np.float32)[0]
        d = (np.asarray(codes, np.int32) - np.int32(L)).astype(np.float32)
        return (d * np.float32(s)).view(np.uint32).copy()

    def expect_f16(halves):
        return np.array([ref_bits(h) for h in halves], np.uint32)

    def zeros(n):
        return np.zeros(n, np.uint32)

    def add(records, k, payload, expect):
        expect = np.asarray(expect, np.uint32)
        if len(expect) != k:
            raise SystemExit(f'expect length {len(expect)} != k {k}')
        records.append((k, payload, expect))

    def legal_codes(w, rng):
        L = (1 << (w - 1)) - 1
        cycle = [0, L, 2 * L, L // 2, L + (L // 3)]
        codes = [(cycle[i % len(cycle)] + i) % (2 * L + 1) for i in range(64)]
        codes[0], codes[1], codes[2] = 0, 2 * L, L
        codes[3] = int(rng.integers(0, 2 * L + 1))
        return codes

    def build_records():
        rng = np.random.default_rng(1)
        scales = [0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x3c00, 0xbc00, 0x4000, 0x7bff, 0x8001]
        records = []
        for w in list(range(2, 13)) + [16]:
            for s in scales:
                if w == 16:
                    halves = [s, 0x0000, 0x8000, 0x3c00, 0xbc00, 0x0001, 0x7bff, 0x7c00, 0xfc00, 0x7e00, 0x7c01]
                    halves = (halves * 6)[:64]
                    halves[63] = int(rng.integers(0, 0x7C00))
                    add(records, 64, block_f16(halves), expect_f16(halves))
                else:
                    codes = legal_codes(w, rng)
                    add(records, 64, block_packed(w, s, codes), expect_packed(w, s, codes))
        parts, exp = [], []
        codes0, halves, codes2 = legal_codes(2, rng), [0x3c00 if i % 2 == 0 else 0x0001 for i in range(64)], legal_codes(12, rng)
        parts += [block_packed(2, 0x3c00, codes0), block_f16(halves), block_packed(12, 0x0400, codes2)]
        exp += [expect_packed(2, 0x3c00, codes0), expect_f16(halves), expect_packed(12, 0x0400, codes2)]
        add(records, 192, b''.join(parts), np.concatenate(exp))
        bits = rng.choice([2, 5, 8, 11, 12, 16], size=(5, 3))
        for r in range(5):
            row, row_exp = b'', []
            for g in range(3):
                w = int(bits[r, g])
                if w == 16:
                    halves = rng.integers(0, 0x7C00, 64).tolist()
                    row += block_f16(halves)
                    row_exp.append(expect_f16(halves))
                else:
                    L = (1 << (w - 1)) - 1
                    codes = rng.integers(0, 2 * L + 1, 64).tolist()
                    sh = int(rng.integers(1, 0x7C00))
                    row += block_packed(w, sh, codes)
                    row_exp.append(expect_packed(w, sh, codes))
            add(records, 192, row, np.concatenate(row_exp))
        rng2 = np.random.default_rng(2)
        good_codes = legal_codes(4, rng2)
        good, good_exp = block_packed(4, 0x3c00, good_codes), expect_packed(4, 0x3c00, good_codes)
        for width in (0, 1, 13, 15, 17, 255):
            add(records, 128, bytes([width]) + b'\x00' * 80, zeros(128))
        add(records, 64, bytes([4, 0x00]), zeros(64))
        add(records, 64, bytes([16]) + b'\x00' * 100, zeros(64))
        add(records, 64, b'', zeros(64))
        for sh in (0x7C00, 0xFC00, 0x7E00, 0x7C01):
            add(records, 64, block_packed(4, sh, good_codes), zeros(64))
        bad_codes = good_codes[:]
        bad_codes[7] = 15  # w = 4, 2L + 1
        add(records, 64, block_packed(4, 0x3c00, bad_codes), zeros(64))
        add(records, 128, good + block_packed(4, 0x3c00, bad_codes), np.concatenate([good_exp, zeros(64)]))
        add(records, 128, good + bytes([9]), np.concatenate([good_exp, zeros(64)]))
        return records

    def quiet_ok(got, want):
        if got == want:
            return True
        if (want & 0x7FC00000) == 0x7F800000 and (want & 0x003FFFFF) != 0:
            return got == (want | 0x00400000)
        return False

    parser = argparse.ArgumentParser(description='bit check for qsel_e4_row')
    parser.add_argument('--exe', help='qsel_e4_test executable')
    parser.add_argument('--dump', help='where the executable writes binary32 bits')
    parser.add_argument('--neon-asm', help='AArch64 assembly of qsel_e4_neon.c; checked, not executed')
    args = parser.parse_args(argv)
    if args.neon_asm:
        text = Path(args.neon_asm).read_text(encoding='utf-8', errors='replace').lower()
        missing = [m for m in ('fcvtl', 'scvtf', 'fmul') if m not in text]
        if missing:
            raise SystemExit(f'{args.neon_asm} is missing {", ".join(missing)} (assembly was not executed)')
        print(f'neon asm has fcvtl, scvtf, fmul ({args.neon_asm})')
    if not args.exe:
        if args.neon_asm:
            return 0
        parser.error('--exe is required unless only --neon-asm is set')
    if not args.dump:
        parser.error('--dump is required with --exe')
    records = build_records()
    src = Path(args.dump).with_name('e4-rows.bin')
    blob = bytearray()
    for k, payload, _expect in records:
        blob += struct.pack('<II', k, len(payload))
        blob += payload
    src.write_bytes(blob)
    run = subprocess.run([args.exe, str(src), args.dump], check=False)
    if run.returncode != 0:
        raise SystemExit(f'{args.exe} exited {run.returncode}')
    raw = np.fromfile(args.dump, dtype='<u4')
    need = sum(k for k, _p, _e in records)
    if raw.size != need:
        raise SystemExit(f'dump has {raw.size} floats, wanted {need}')
    at = bad = 0
    for idx, (k, _payload, expect) in enumerate(records):
        got = raw[at:at + k]
        at += k
        for i in range(k):
            if not quiet_ok(int(got[i]), int(expect[i])):
                if bad < 8:
                    print(f'row {idx} elem {i}: got 0x{int(got[i]):08x} want 0x{int(expect[i]):08x}', file=sys.stderr)
                bad += 1
    if bad:
        raise SystemExit(f'{bad} mismatches')
    print(f'e4 bit match ok ({len(records)} rows)')
    return 0


if __name__ == '__main__':
    import sys
    sys.exit(_host_check(sys.argv[1:]))
