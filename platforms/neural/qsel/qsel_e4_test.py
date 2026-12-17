#!/usr/bin/env python3
"""E4B11（dtype 5）權重的測試：隨機小模型（隱藏層線性權重為 E4B11，輸入嵌入與輸出層為 f16）。

  python3 -I qsel_e4_test.py --lib build/libqsel.so

檢查：與「存著同樣數值的 f32 檔」逐位元相同（解碼是精確的，所以三份核心與孿生檔都必須一樣）、對 float64 參考的誤差、
1／3 執行緒相同、壞檔（偏移表、位寬、碼超界、尺度非有限、dtype 用在輸出層、舊版本檔頭）一律拒絕或還原成 0 而不越界。
"""
import argparse
import hashlib
import os
import struct
import sys
import tempfile
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qsel_convert as conv  # noqa: E402
import qsel_e4_ref as e4  # noqa: E402
import qsel_reference as ref  # noqa: E402
from qsel_parity import Qsel, random_inputs  # noqa: E402

DT_E4B11, DT_U32 = 5, 6
CFG = dict(hidden=128, layers=2, heads=2, head_dim=64, inter=128, vocab=301, n_bases=20, n_tones=6, n_types=3,
           block=16, reading_type=1, eps=float(np.float32(1e-5)), attn_scale=0.125)


def build(path, twin=False, seed=3):
    """twin＝False：E4B11 檔；True：數值相同的 f32 檔。回傳各 E4 矩陣解碼後的值（供對照）。"""
    rng = np.random.default_rng(seed)
    D, I, V = CFG['hidden'], CFG['inter'], CFG['vocab']
    out_ids = np.concatenate([[4, 6], np.arange(8, V)]).astype(np.int64)
    cfg = dict(CFG, n_out=len(out_ids), inv_freq=(10000.0 ** (-np.arange(0, 64, 2) / 64)).astype(np.float32))
    blobs = []

    def f32(slot, a):
        a = np.ascontiguousarray(a, np.float32)
        blobs.append((slot, conv.DT_F32, a.shape[0], a.shape[1], a.tobytes()))

    def lin(slot, n, k, scale):
        q, sc, bits, fp = e4.random_matrix(rng, n, k, scale)
        data, off = e4.encode(q, sc, bits, fp)
        if twin:
            f32(slot, e4.decode(data, off, k))
        else:
            blobs.append((slot, DT_E4B11, n, k, data))
            blobs.append((slot + 1, DT_U32, 1, n + 1, off.tobytes()))
    norm = lambda: 1 + 0.1 * rng.standard_normal((1, D))
    f32(conv.S_EMB_NORM, norm())
    f32(conv.S_FINAL_NORM, norm())
    f32(conv.S_HEAD_DENSE, rng.standard_normal((D, D)) / np.sqrt(D))
    f32(conv.S_HEAD_NORM, norm())
    emb = np.float16(rng.standard_normal((V, D)))
    if twin:
        f32(conv.S_DEC_EMB, emb.astype(np.float32))
    else:
        blobs.append((conv.S_DEC_EMB, conv.DT_F16, V, D, emb.tobytes()))
    f32(conv.S_BASE_EMB, rng.standard_normal((CFG['n_bases'], D)))
    f32(conv.S_TONE_EMB, rng.standard_normal((CFG['n_tones'], D)))
    f32(conv.S_TYPE_EMB, rng.standard_normal((CFG['n_types'], D)))
    blobs.append((conv.S_OUT_IDS, conv.DT_I64, 1, len(out_ids), out_ids.tobytes()))
    bias = rng.standard_normal((1, V))
    bias[0, np.setdiff1d(np.arange(V), out_ids)] = -np.inf
    f32(conv.S_OUT_BIAS, bias)
    for l in range(CFG['layers']):
        b = conv.S_LAYER0 + l * conv.S_LAYER_STRIDE
        if l:
            f32(b + conv.L_ATTN_NORM, norm())
        f32(b + conv.L_MLP_NORM, norm())
        for s_, n, k in ((conv.L_Q_Q, D, D), (conv.L_K_Q, D, D), (conv.L_V_Q, D, D), (conv.L_O_Q, D, D),
                         (conv.L_UP_Q, 2 * I, D), (conv.L_DOWN_Q, D, I)):
            lin(b + s_, n, k, 0.6 / np.sqrt(k))
    data, table = b'', []
    for slot, dt, rows, cols, raw in sorted(blobs):
        data += b'\0' * (-len(data) % 64)
        table.append((slot, dt, rows, cols, len(data), len(raw)))
        if slot == conv.S_DEC_EMB:
            table.append((conv.S_OUT_Q, dt, rows, cols, len(data), len(raw)))
        data += raw
    table.sort()
    h = conv.header(cfg, table, conv.DATA_ALIGN, len(data), hashlib.sha256(data).digest(), b'\0' * 32, version=3)
    with open(path, 'wb') as f:
        f.write(h + b'\0' * (conv.DATA_ALIGN - len(h)) + data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lib', required=True)
    args = ap.parse_args()
    failures = []

    def check(cond, what):
        if not cond:
            failures.append(what)
            print('FAIL', what)
    with tempfile.TemporaryDirectory() as tmp:
        pe, pt = os.path.join(tmp, 'e4.qsel'), os.path.join(tmp, 'twin.qsel')
        build(pe)
        build(pt, twin=True)
        check(os.path.getsize(pe) < os.path.getsize(pt), 'E4B11 file is not smaller than its f32 twin')
        model = ref.load(pt)
        a1, a3, b1 = Qsel(args.lib, pe, None, 1), Qsel(args.lib, pe, None, 3), Qsel(args.lib, pt, None, 1)
        rng = np.random.default_rng(9)
        worst = 0.0
        for i in range(40):
            x, _ = random_inputs(rng, vocab=CFG['vocab'], n_bases=CFG['n_bases'], max_syllables=10)
            want, got = ref.forward(model, x), a1.score(x)
            d = float(np.max(np.abs(got - want) / np.maximum(1.0, np.abs(want))))
            worst = max(worst, d)
            check(d < 2e-5, f'e4 case {i}: relative difference {d:.2e} from float64')
            check(np.array_equal(got, b1.score(x)), f'e4 case {i}: differs from the f32 file holding the decoded values')
            check(np.array_equal(got, a3.score(x)), f'e4 case {i}: thread counts differ')
        print(f'e4b11: 40 random cases, largest relative difference from float64 {worst:.2e}')
        for q in (a1, a3, b1):
            q.close()

        raw = open(pe, 'rb').read()
        hdr_len = int.from_bytes(raw[12:16], 'little')
        ntab = struct.unpack_from('<I', raw, 416)[0]

        def refile(name, edit, body=None):
            h = bytearray(raw if body is None else body)
            edit(h)
            struct.pack_into('<I', h, 16, 0)
            struct.pack_into('<I', h, 16, zlib.crc32(bytes(h[:hdr_len])) & 0xffffffff)
            p = os.path.join(tmp, name)
            open(p, 'wb').write(h)
            return p

        def entry(slot):
            for i in range(ntab):
                if struct.unpack_from('<I', raw, 424 + 32 * i)[0] == slot:
                    return 424 + 32 * i
        wq, wq_off = entry(conv.S_LAYER0 + conv.L_Q_Q), entry(conv.S_LAYER0 + conv.L_Q_Q + 1)

        def refused(name, edit):
            try:
                Qsel(args.lib, refile('bad.qsel', edit), None, 1).close()
                check(False, f'{name} accepted')
            except RuntimeError:
                pass
        refused('E4B11 in a v2 header', lambda h: struct.pack_into('<I', h, 8, 2))
        refused('a version newer than this reader', lambda h: struct.pack_into('<I', h, 8, 4))
        refused('E4B11 without its offset table', lambda h: struct.pack_into('<I', h, wq_off + 4, conv.DT_F32))
        refused('E4B11 with an f32 table length', lambda h: struct.pack_into('<Q', h, wq + 24, 4 * 128 * 128))
        refused('E4B11 length larger than the largest blocks', lambda h: struct.pack_into('<Q', h, wq + 24, 129 * 2 * 128))
        refused('offset table of the wrong length', lambda h: struct.pack_into('<I', h, wq_off + 12, 129 + 1))
        refused('E4B11 used for the output layer', lambda h: struct.pack_into('<I', h, entry(conv.S_DEC_EMB) + 4, DT_E4B11))
        refused('column count not a multiple of 64', lambda h: struct.pack_into('<I', h, wq + 12, 96))
        # 資料段內的破壞（先找到 wq 的資料位置）：位寬、碼超界、尺度非有限。檔頭不變，資料段 SHA 由 qsel 不查，
        # 所以檔本身仍能開，分數必須是有限值（壞塊還原成 0），並且不越界（ASan 版會抓）。
        off_q = struct.unpack_from('<Q', raw, wq + 16)[0]
        base = struct.unpack_from('<Q', raw, 24)[0]
        x, _ = random_inputs(np.random.default_rng(1), vocab=CFG['vocab'], n_bases=CFG['n_bases'], max_syllables=6)
        for name, patch in (('bad width 0', (0, 0)), ('bad width 13', (0, 13)), ('bad width 255', (0, 255)),
                            ('width 12 near the row end', (0, 12)), ('width 16 near the row end', (0, 16))):
            body = bytearray(raw)
            body[base + off_q + patch[0]] = patch[1]
            p = os.path.join(tmp, 'dmg.qsel')
            open(p, 'wb').write(body)
            try:
                q = Qsel(args.lib, p, None, 1)
                s = q.score(x)
                check(np.isfinite(s[np.isfinite(s)]).all(), f'{name}: scores not finite')
                q.close()
            except RuntimeError:
                pass
        body = bytearray(raw)
        i = base + off_q
        w = body[i]
        if w != 16:
            body[i + 1:i + 3] = struct.pack('<H', 0x7c00)  # 尺度＝+Inf
            open(os.path.join(tmp, 'dmg2.qsel'), 'wb').write(body)
            q = Qsel(args.lib, os.path.join(tmp, 'dmg2.qsel'), None, 1)
            q.score(x)
            q.close()
        for cut in (1, 64, 4096):
            open(os.path.join(tmp, 'cut.qsel'), 'wb').write(raw[:-cut])
            try:
                Qsel(args.lib, os.path.join(tmp, 'cut.qsel'), None, 1).close()
                check(False, f'E4B11 file cut by {cut} bytes accepted')
            except RuntimeError:
                pass
    if failures:
        print(len(failures), 'failures')
        return 1
    print('ok')
    return 0


if __name__ == '__main__':
    sys.exit(main())
