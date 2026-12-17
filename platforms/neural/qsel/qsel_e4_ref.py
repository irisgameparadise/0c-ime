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
