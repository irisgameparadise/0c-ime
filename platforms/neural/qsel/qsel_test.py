#!/usr/bin/env python3
"""Tests of libqsel that need no model: a small random model in the same format.

  python3 -I qsel_test.py --lib build/libqsel.so

Checks scores against the float64 reference (qsel_reference.py) on random legal
inputs with odd sizes (vocabulary, rows and positions not multiples of the tiles),
that 1, 2 and 3 threads give the same bits, that the packed entry point matches,
that a row with nothing allowed is weighed as onnxruntime does, that the prefix
cache gives the same bits as scoring without it (typing sequences, and inputs where
the prefix must not be reused), and that bad inputs and damaged files are refused.
Needs numpy.
"""
import argparse
import ctypes
import hashlib
import os
import struct
import sys
import tempfile
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qsel_convert as conv  # noqa: E402
import qsel_reference as ref  # noqa: E402
from punct_parity import compare_probs  # noqa: E402
from qsel_parity import NAMES, Inputs, Qsel, build_inputs, pack, random_inputs  # noqa: E402

CFG = dict(hidden=128, layers=2, heads=2, head_dim=64, inter=96, vocab=301, n_bases=20, n_tones=6, n_types=3,
           block=16, reading_type=1, eps=float(np.float32(1e-5)), attn_scale=0.125)


LRTAB_SLOT, COLD_SLOT, DT_LRTAB, DT_COLD = 528, 529, 7, 8
LR_K, LR_HOT_RHO, LR_CHUNK = 8, 0.5, 8
U64 = 2.0 ** -53


def f16_up(x):
    h = np.float16(x)
    return np.nextafter(h, np.float16(np.inf)) if float(h) < x else h


def lowrank_parts(table):
    """f16 輸出表 → (LRTAB 位元組, COLD 位元組)。同 internal/neural/qsel/lowrank.go 的拆法與誤差界（numpy 版，
    特徵分解用 eigh）：μ̂、Q̂（f32）、ĉ（f16）、ρ、τ（向上取整的 f16）、M／F／Cmax／Wmax、完整表的 SHA-256 與 CRC32。"""
    V, D = table.shape
    K = LR_K
    w = table.astype(np.float64)
    mu = (w.mean(axis=0)).astype(np.float32).astype(np.float64)
    x = w - mu
    vals, vecs = np.linalg.eigh(x.T @ x)
    q = vecs[:, ::-1][:, :K].T.astype(np.float32).astype(np.float64)  # [K][D]
    up = 1 + 2.0 ** -40
    gam = lambda n: n * U64 / (1 - n * U64)
    F = np.sqrt((q * q).sum()) * up
    M = np.sqrt((mu * mu).sum()) * up
    cold, hot, coef, rho, tau, cmax = [], [], [], [], [], 0.0
    rowmap = np.zeros(V, np.uint32)
    for v in range(V):
        c = np.float16(q @ x[v])
        cd = c.astype(np.float64)
        r = w[v] - mu - q.T @ cd
        ab = np.abs(w[v]) + np.abs(mu) + np.abs(q.T) @ np.abs(cd)
        er = gam(K + 2) * np.sqrt((ab * ab).sum())
        rh = (np.sqrt((r * r).sum()) + er) * up
        t = q @ r
        tv = (np.sqrt((t * t).sum()) + gam(D + 2) * np.sqrt(((np.abs(q) @ np.abs(r)) ** 2).sum()) + F * er) * up
        if not np.isfinite(rh) or rh > 65504 or tv > 65504 or float(f16_up(rh)) >= LR_HOT_RHO:
            rowmap[v] = len(hot)
            hot.append(table[v])
        else:
            rowmap[v] = 0x80000000 | len(cold)
            cold.append(table[v])
            coef.append(c), rho.append(f16_up(rh)), tau.append(f16_up(tv))
            cmax = max(cmax, float(np.sqrt((cd * cd).sum())) * up)
    wmax = float(np.sqrt((w * w).sum(axis=1)).max()) * up
    f32up = lambda a: float(np.nextafter(np.float32(a), np.float32(np.inf))) if float(np.float32(a)) < a else float(np.float32(a))
    nc, nh = len(cold), len(hot)
    cold_raw = b''.join(r.astype('<f2').tobytes() for r in cold)
    full = table.astype('<f2').tobytes()
    chunks = [hashlib.sha256(cold_raw[i * 2 * D * LR_CHUNK:(i + 1) * 2 * D * LR_CHUNK]).digest()
              for i in range((nc + LR_CHUNK - 1) // LR_CHUNK)]
    secs = [mu.astype('<f4').tobytes(), q.astype('<f4').tobytes(), b''.join(c.astype('<f2').tobytes() for c in coef),
            b''.join(r.astype('<f2').tobytes() for r in rho), b''.join(r.astype('<f2').tobytes() for r in tau),
            rowmap.astype('<u4').tobytes(), b''.join(chunks), b''.join(r.astype('<f2').tobytes() for r in hot)]
    pos, offs = 256, []
    for sec in secs:
        offs.append(pos)
        pos += (len(sec) + 63) // 64 * 64
    b = bytearray(pos)
    b[0:4] = b'QLR1'
    struct.pack_into('<7I', b, 8, 1, V, D, K, nh, nc, LR_CHUNK)
    struct.pack_into('<4f', b, 40, f32up(M), f32up(F), f32up(cmax), f32up(wmax))
    b[56:88] = hashlib.sha256(full).digest()
    struct.pack_into('<I', b, 88, zlib.crc32(full) & 0xffffffff)
    for i, sec in enumerate(secs):
        struct.pack_into('<QQ', b, 96 + 16 * i, offs[i], len(sec))
        b[offs[i]:offs[i] + len(sec)] = sec
    return bytes(b), cold_raw


def lowrank_table(seed=5):
    """低秩結構加小雜訊的輸出表，約三分之一的列雜訊大（會是熱列），其餘是冷列。"""
    rng = np.random.default_rng(seed)
    V, D = CFG['vocab'], CFG['hidden']
    t = rng.standard_normal((V, 6)) @ rng.standard_normal((6, D)) * 0.3 + rng.standard_normal(D) * 0.2
    noise = np.where(np.arange(V)[:, None] % 3 == 0, 1.0, 0.01)
    return t + noise * rng.standard_normal((V, D))


def build(path, seed=1, fmt='q4', emb=None):
    """隨機小模型。fmt：q4（v1，4-bit 權重）；f16（v3，線性層與輸入嵌入／輸出層為 binary16，輸出層與輸入嵌入共用同一段）；
    f32（v2，f32，權重值與 f16 版逐值相同：同一個種子下是 f16 版的 f32 孿生，分數必須逐位元相同）。"""
    rng = np.random.default_rng(seed)
    D, I, V = CFG['hidden'], CFG['inter'], CFG['vocab']
    out_ids = np.concatenate([[4, 6], np.arange(8, V)]).astype(np.int64)
    cfg = dict(CFG, n_out=len(out_ids), inv_freq=(10000.0 ** (-np.arange(0, 64, 2) / 64)).astype(np.float32))
    blobs = []

    def f32(slot, a):
        a = np.ascontiguousarray(a, np.float32)
        blobs.append((slot, conv.DT_F32, a.shape[0], a.shape[1], a.tobytes()))

    def q4(slot, n, k, scale):
        if fmt != 'q4':
            w = np.float16(rng.standard_normal((n, k)) * scale)  # 兩種 v2 版取同樣的 binary16 值
            if fmt in ('f16', 'lowrank'):
                blobs.append((slot, conv.DT_F16, n, k, w.tobytes()))
            else:
                f32(slot, w.astype(np.float32))
            return
        q = rng.integers(0, 256, (n, k // 2), dtype=np.uint8)
        blobs.append((slot, conv.DT_Q4B16, n, k, q.tobytes()))
        f32(slot + 1, rng.uniform(0.2, 1.0, (n, k // 16)) * scale)
    norm = lambda: 1 + 0.1 * rng.standard_normal((1, D))
    f32(conv.S_EMB_NORM, norm())
    f32(conv.S_FINAL_NORM, norm())
    f32(conv.S_HEAD_DENSE, rng.standard_normal((D, D)) / np.sqrt(D))
    f32(conv.S_HEAD_NORM, norm())
    if fmt == 'q4':
        f32(conv.S_DEC_EMB, rng.standard_normal((V, D)))
    else:
        emb = np.float16(rng.standard_normal((V, D)) if emb is None else emb)
        if fmt == 'lowrank':
            lr_blob, cold_raw = lowrank_parts(emb)
            blobs.append((LRTAB_SLOT, DT_LRTAB, 1, len(lr_blob), lr_blob))
        elif fmt == 'f16':
            blobs.append((conv.S_DEC_EMB, conv.DT_F16, V, D, emb.tobytes()))
        else:
            f32(conv.S_DEC_EMB, emb.astype(np.float32))
    f32(conv.S_BASE_EMB, rng.standard_normal((CFG['n_bases'], D)))
    f32(conv.S_TONE_EMB, rng.standard_normal((CFG['n_tones'], D)))
    f32(conv.S_TYPE_EMB, rng.standard_normal((CFG['n_types'], D)))
    blobs.append((conv.S_OUT_IDS, conv.DT_I64, 1, len(out_ids), out_ids.tobytes()))
    bias = rng.standard_normal((1, V))
    bias[0, np.setdiff1d(np.arange(V), out_ids)] = -np.inf
    f32(conv.S_OUT_BIAS, bias)
    tied = fmt not in ('q4', 'lowrank')  # v2：輸出層與輸入嵌入共用同一段（slot 10 指向 slot 4 的位置）
    if fmt == 'q4':
        q4(conv.S_OUT_Q, V, D, 0.1)
    for l in range(CFG['layers']):
        b = conv.S_LAYER0 + l * conv.S_LAYER_STRIDE
        if l:
            f32(b + conv.L_ATTN_NORM, norm())
        f32(b + conv.L_MLP_NORM, norm())
        for s_, n, k in ((conv.L_Q_Q, D, D), (conv.L_K_Q, D, D), (conv.L_V_Q, D, D), (conv.L_O_Q, D, D),
                         (conv.L_UP_Q, 2 * I, D), (conv.L_DOWN_Q, D, I)):
            q4(b + s_, n, k, 0.6 / np.sqrt(k))
    data, table = b'', []
    for slot, dt, rows, cols, raw in sorted(blobs):
        data += b'\0' * (-len(data) % 64)  # the smallest alignment the runtime accepts
        table.append((slot, dt, rows, cols, len(data), len(raw)))
        if tied and slot == conv.S_DEC_EMB:
            table.append((conv.S_OUT_Q, dt, rows, cols, len(data), len(raw)))
        data += raw
    table.sort()
    import hashlib
    hot_len = len(data)
    tail = b''
    if fmt == 'lowrank' and cold_raw:
        pad = -hot_len % 4096
        cold_off = hot_len + pad
        table.append((COLD_SLOT, DT_COLD, len(cold_raw) // (2 * D), D, cold_off, len(cold_raw)))
        table.sort()
        tail = b'\0' * pad + cold_raw
    h = conv.header(cfg, table, conv.DATA_ALIGN, hot_len, hashlib.sha256(data).digest(), b'\0' * 32,
                    version=1 if fmt == 'q4' else 3 if fmt in ('f16', 'lowrank') else 2)
    if fmt == 'lowrank':  # offset 420：bit0 冷尾段、bit1 低秩；重算檔頭 CRC
        h = bytearray(h)
        struct.pack_into('<I', h, 420, (1 if cold_raw else 0) | 2)
        struct.pack_into('<I', h, 16, 0)
        struct.pack_into('<I', h, 16, zlib.crc32(bytes(h[:struct.unpack_from('<I', h, 12)[0]])) & 0xffffffff)
        h = bytes(h)
    with open(path, 'wb') as f:
        f.write(h + b'\0' * (conv.DATA_ALIGN - len(h)) + data + tail)


def typing(rng, steps):
    """同一句打字時的請求：前文不變，讀音一次多一個音節或換掉最後一個音節，候選每次都變。"""
    V = CFG['vocab']
    ctx = [int(rng.integers(8, V)) for _ in range(int(rng.choice([0, int(rng.integers(1, 30))])))]
    sounds = [(int(rng.integers(2, CFG['n_bases'])), int(rng.integers(0, 6)))]
    out = []
    while len(out) < steps:
        if len(sounds) < 2 or rng.random() < 0.6:
            sounds.append((int(rng.integers(2, CFG['n_bases'])), int(rng.integers(0, 6))))
        else:
            sounds[-1] = (int(rng.integers(2, CFG['n_bases'])), int(rng.integers(0, 6)))
        n = len(sounds)
        first = [int(rng.integers(8, V)) for _ in range(n)]
        cands = {tuple(first)}
        while len(cands) < int(rng.integers(2, 9)):
            cands.add(tuple(first[i] if rng.random() < 0.6 else int(rng.integers(8, V)) for i in range(n)))
        text = rng.random() < 0.1
        neutral = not text and sounds[-1][1] not in (0, 5) and rng.random() < 0.3
        out.append(build_inputs(ctx, sounds, [list(c) for c in sorted(cands)], text, neutral))
    return out


def prefix_tests(lib, path, check):
    """前綴快取的分數跟不開快取逐位元相同，而且只在確定相同的地方沿用。"""
    plain = Qsel(lib, path, None, 1)
    cached = [Qsel(lib, path, None, t) for t in (1, 3)]
    check(cached[0].prefix_cache(-1) == 3, 'negative prefix rows accepted')
    check(cached[0].prefix_cache(1000) == 0 and cached[1].prefix_cache(24) == 0, 'prefix cache refused')
    rng = np.random.default_rng(336)
    reused = rows = calls = 0
    seqs = [typing(rng, int(rng.integers(3, 9))) for _ in range(12)]
    # 中間插入：重複上一個請求、另一句的請求、候選樹有一列整列遮掉的請求
    seqs.insert(3, [seqs[2][-1]])
    y = {k: v.copy() for k, v in seqs[5][-1].items()}
    y['mask'][0, 0, -1, :] = False
    seqs.insert(6, [y])
    for seq in seqs:
        for x in seq:
            want = plain.score(x).view(np.uint32)
            for q in cached:
                check(np.array_equal(q.score(x).view(np.uint32), want), f'prefix cache changed the scores (call {calls})')
            r, kept, nbytes = cached[0].prefix_info()
            check(kept <= x['ids'].shape[-1] and nbytes > 0, f'call {calls}: kept {kept} rows, {nbytes} bytes')
            check(cached[1].prefix_info()[1] <= 24, 'the cache kept more rows than allowed')
            reused, rows, calls = reused + r, rows + x['ids'].shape[-1], calls + 1
    check(reused > rows // 4, f'typing reused only {reused} of {rows} rows')
    print(f'prefix cache: {calls} calls in {len(seqs)} sentences, same bits, {reused} of {rows} rows reused')

    # 輸入大多相同、但不能全部沿用的情況：沿用的話快取的列會算錯。
    base = typing(np.random.default_rng(5), 3)[-1]
    L = base['ids'].shape[-1]
    S = int(np.nonzero(base['ids'][0] == 3)[0][0]) - 1  # 最後一個音節分支之前的列數
    proj0 = int(base['proj_pos'].min())

    def edited(name, fn, want_reused):
        y = {k: v.copy() for k, v in base.items()}
        fn(y)
        want = plain.score(y).view(np.uint32)
        q = cached[0]
        q.score(base)
        got = q.score(y).view(np.uint32)
        r = q.prefix_info()[0]
        check(np.array_equal(got, want), f'{name}: scores differ from scoring without the cache')
        check(r == want_reused, f'{name}: reused {r} rows, want {want_reused}')
        q.score(y)  # 反過來：快取 y，再算 base
        check(np.array_equal(q.score(base).view(np.uint32), plain.score(base).view(np.uint32)), f'{name}: back to base differs')
    r = S // 2
    edited('same inputs', lambda y: None, proj0)
    edited('a tone changed', lambda y: y['tones'].__setitem__((0, r), (y['tones'][0, r] + 1) % 6), r)
    edited('a position changed', lambda y: y['positions'].__setitem__((0, r), y['positions'][0, r] + 1), r)
    edited('a prefix row attends past the prefix', lambda y: y['mask'].__setitem__((0, 0, r, L - 1), True), r)
    edited('a prefix row attends less', lambda y: y['mask'].__setitem__((0, 0, r, 0), False), r)
    edited('a prefix row attends nothing', lambda y: y['mask'].__setitem__((0, 0, r, slice(None)), False), r)
    edited('a projected row in the prefix', lambda y: y.__setitem__('proj_pos', np.concatenate([[r], y['proj_pos']])), r)

    # 記憶體要還得回來：關掉快取時，以及記憶體警告（release_pages）時。
    q = cached[0]
    q.score(base)
    check(q.prefix_info()[2] > 0, 'nothing kept')
    q.release_pages()
    check(q.prefix_info()[1:] == (0, 0), 'release_pages kept the prefix')
    q.score(base)
    q.score(base)
    check(q.prefix_info()[0] > 0, 'no reuse after release_pages')
    check(q.prefix_cache(0) == 0 and q.prefix_info()[1:] == (0, 0), 'turning the cache off kept it')
    q.score(base)
    check(q.prefix_info() == (0, 0, 0), 'a cache that is off kept rows')
    for h in [plain] + cached:
        h.close()


def weight_format_tests(lib, tmp, check):
    """binary16 權重（dtype 4）：對 float64 參考的誤差、與 f32 孿生逐位元相同、1／3 執行緒相同、舊版讀取器與壞檔拒絕。"""
    h16, h32 = os.path.join(tmp, 'f16.qsel'), os.path.join(tmp, 'f16twin.qsel')
    build(h16, fmt='f16')
    build(h32, fmt='f32')
    check(os.path.getsize(h16) < os.path.getsize(h32), 'f16 file is not smaller than its f32 twin')
    model = ref.load(h16)
    a1, a3, b1 = Qsel(lib, h16, None, 1), Qsel(lib, h16, None, 3), Qsel(lib, h32, None, 1)
    rng = np.random.default_rng(16)
    worst = 0.0
    for i in range(40):
        x, _ = random_inputs(rng, vocab=CFG['vocab'], n_bases=CFG['n_bases'], max_syllables=10)
        want, got = ref.forward(model, x), a1.score(x)
        d = float(np.max(np.abs(got - want) / np.maximum(1.0, np.abs(want))))
        worst = max(worst, d)
        check(d < 2e-5, f'f16 case {i}: relative difference {d:.2e} from float64')
        check(np.array_equal(got, b1.score(x)), f'f16 case {i}: differs from the f32 file holding the same values')
        check(np.array_equal(got, a3.score(x)), f'f16 case {i}: thread counts differ')
    print(f'f16: 40 random cases, largest relative difference from float64 {worst:.2e}')
    for q in (a1, a3, b1):
        q.close()
    raw = open(h16, 'rb').read()
    hdr_len = int.from_bytes(raw[12:16], 'little')

    def refile(name, edit):
        """改檔頭、重算 CRC，只留要測的那一處不合法。"""
        h = bytearray(raw)
        edit(h)
        struct.pack_into('<I', h, 16, 0)
        struct.pack_into('<I', h, 16, zlib.crc32(bytes(h[:hdr_len])) & 0xffffffff)
        p = os.path.join(tmp, name)
        open(p, 'wb').write(h)
        return p

    def entry(slot):
        for i in range(struct.unpack_from('<I', raw, 416)[0]):
            if struct.unpack_from('<I', raw, 424 + 32 * i)[0] == slot:
                return 424 + 32 * i
    layer_q = entry(conv.S_LAYER0 + conv.L_Q_Q)
    for name, edit in (
            ('dtype unknown to this reader (5)', lambda h: struct.pack_into('<I', h, layer_q + 4, 5)),
            ('f16 table length of an f32 table', lambda h: struct.pack_into('<Q', h, layer_q + 24, 4 * 128 * 128)),
            ('f16 table with a reader-v1 header', lambda h: struct.pack_into('<I', h, 8, 1)),
            ('f16 table with a v2 header', lambda h: struct.pack_into('<I', h, 8, 2)),
            ('a version newer than this reader', lambda h: struct.pack_into('<I', h, 8, 4)),
            ('an unknown header flag', lambda h: struct.pack_into('<I', h, 420, 4)),
            ('a cold-tail flag without a cold section', lambda h: struct.pack_into('<I', h, 420, 1)),
            ('a low-rank flag without a low-rank table', lambda h: struct.pack_into('<I', h, 420, 2)),
            ('f16 linear layer with a scale table', lambda h: struct.pack_into('<I', h, layer_q + 4, conv.DT_Q4B16)),
            ('f16 embedding of the wrong shape', lambda h: struct.pack_into('<I', h, entry(conv.S_DEC_EMB) + 8, CFG['vocab'] - 1))):
        p = refile('bad16.qsel', edit)
        try:
            Qsel(lib, p, None, 1).close()
            check(False, f'{name} accepted')
        except RuntimeError:
            pass
    # v1 的檔頭不能含 f16；v2 的 f32 檔照舊可讀（上面 f32 孿生）。先確認重算 CRC 後的原檔本身可開。
    p = refile('same16.qsel', lambda h: None)
    Qsel(lib, p, None, 1).close()
    for cut in (1, 2, 64, 4096):
        open(os.path.join(tmp, 'cut16.qsel'), 'wb').write(raw[:-cut])
        try:
            Qsel(lib, os.path.join(tmp, 'cut16.qsel'), None, 1).close()
            check(False, f'f16 file cut by {cut} bytes accepted')
        except RuntimeError:
            pass



def setenv(key, value):
    """環境變數也要讓函式庫看到（Windows 上 MinGW 建的 DLL 用 msvcrt，跟 Python 的 ucrt 是兩份環境）。"""
    if value is None:
        os.environ.pop(key, None)
    else:
        os.environ[key] = value
    if os.name == 'nt':
        ctypes.cdll.msvcrt._putenv(f'{key}={value or ""}'.encode())


def lowrank_tests(lib, tmp, check):
    """低秩輸出表（LRTAB／COLD）：精確路徑與 f16 孿生逐位元相同、區間包住精確分、碟型與退回開關、壞檔拒絕。"""
    emb = lowrank_table()
    p16, plr = os.path.join(tmp, 'lr16.qsel'), os.path.join(tmp, 'lr.qsel')
    build(p16, fmt='f16', emb=emb)
    build(plr, fmt='lowrank', emb=emb)
    raw = open(plr, 'rb').read()
    setenv('QSEL_DISK', 'ssd')
    setenv('QSEL_WEIGHTS_FALLBACK', None)
    base = Qsel(lib, p16, None, 1)
    low1, low3 = Qsel(lib, plr, None, 1), Qsel(lib, plr, None, 3)
    check(low1.format() == 0x31, f'lowrank format 0x{low1.format():x}, want F16|LOWRANK|LOWRANK_ON')
    rng = np.random.default_rng(1217)
    undecided = 0
    for i in range(30):
        x, _ = random_inputs(rng, vocab=CFG['vocab'], n_bases=CFG['n_bases'], max_syllables=10)
        s = base.score(x)
        check(np.array_equal(s, low1.score(x)), f'lowrank case {i}: exact path differs from the f16 file')
        check(np.array_equal(s, low3.score(x)), f'lowrank case {i}: thread counts differ')
        lo, hi = low1.bounds(x)
        if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
            undecided += 1  # 這個建置沒有 exp／log 的常數：不認證（區間是 -inf..+inf），仍然是對的區間
        check(bool(np.all((lo <= s) & (s <= hi))), f'lowrank case {i}: score outside [lo, hi]')
        check(not low1.last_exact.any(), f'lowrank case {i}: exact flag set while the low-rank path is on')
    print(f'lowrank: 30 cases bit-identical to the f16 file, intervals hold ({undecided} undecidable on this build)')
    for q in (low1, low3):
        q.close()
    # 碟型與退回：HDD、UNKNOWN、QSEL_WEIGHTS_FALLBACK=1 都不啟用，區間縮成精確分數
    for env, val in (('QSEL_DISK', 'hdd'), ('QSEL_DISK', 'unknown'), ('QSEL_WEIGHTS_FALLBACK', '1')):
        setenv('QSEL_DISK', 'ssd')
        setenv(env, val)
        q = Qsel(lib, plr, None, 1)
        check(q.format() == 0x11, f'{env}={val}: format 0x{q.format():x}, want LOWRANK without LOWRANK_ON')
        x, _ = random_inputs(rng, vocab=CFG['vocab'], n_bases=CFG['n_bases'], max_syllables=8)
        s = q.score(x)
        lo, hi = q.bounds(x)
        check(np.array_equal(lo, s) and np.array_equal(hi, s) and q.last_exact.all(), f'{env}={val}: bounds are not the exact score')
        q.close()
    setenv('QSEL_DISK', 'ssd')
    setenv('QSEL_WEIGHTS_FALLBACK', None)
    base.close()
    # 壞檔
    hdr_len = int.from_bytes(raw[12:16], 'little')

    def entry(slot):
        for i in range(struct.unpack_from('<I', raw, 416)[0]):
            if struct.unpack_from('<I', raw, 424 + 32 * i)[0] == slot:
                return 424 + 32 * i

    def variant(name, edit, data_edit=None):
        h = bytearray(raw)
        edit(h)
        struct.pack_into('<I', h, 16, 0)
        struct.pack_into('<I', h, 16, zlib.crc32(bytes(h[:hdr_len])) & 0xffffffff)
        if data_edit:
            data_edit(h)
        pth = os.path.join(tmp, 'badlr.qsel')
        open(pth, 'wb').write(h)
        return pth

    def opens(pth):
        try:
            Qsel(lib, pth, None, 1).close()
            return True
        except RuntimeError:
            return False
    lr_entry, cold_entry = entry(LRTAB_SLOT), entry(COLD_SLOT)
    check(opens(variant('same', lambda h: None)), 'recomputed-CRC lowrank file does not open')
    cold_off = 65536 + struct.unpack_from('<Q', raw, cold_entry + 16)[0]
    lr_off = 65536 + struct.unpack_from('<Q', raw, lr_entry + 16)[0]
    rowmap_at = struct.unpack_from('<Q', raw, lr_off + 96 + 16 * 5)[0]
    for name, edit, dedit in (
            ('a low-rank file without the low-rank flag', lambda h: struct.pack_into('<I', h, 420, 1), None),
            ('a cold section without the cold-tail flag', lambda h: struct.pack_into('<I', h, 420, 2), None),
            ('a low-rank table of a v2 file', lambda h: struct.pack_into('<I', h, 8, 2), None),
            ('a cold section inside the hashed data', lambda h: struct.pack_into('<Q', h, cold_entry + 16, 64), None),
            ('a cold section of the wrong length', lambda h: struct.pack_into('<Q', h, cold_entry + 24, 2 * 128 * 8), None),
            ('a low-rank table of the wrong dtype', lambda h: struct.pack_into('<I', h, lr_entry + 4, conv.DT_F32), None),
            ('a row map that is not a bijection', lambda h: None,
             lambda h: h.__setitem__(slice(lr_off + rowmap_at, lr_off + rowmap_at + 4), bytes(h[lr_off + rowmap_at + 4:lr_off + rowmap_at + 8]))),
            ('a bad magic', lambda h: None, lambda h: h.__setitem__(lr_off, ord('X')))):
        check(not opens(variant(name, edit, dedit)), f'{name} accepted')
    # 冷段損毀：讀回時分塊雜湊不符，分數回錯誤（不是壞分數）；其他塊與熱列不受影響
    h = bytearray(raw)
    h[cold_off + 5] ^= 0x10
    bad = os.path.join(tmp, 'coldflip.qsel')
    open(bad, 'wb').write(h)
    q = Qsel(lib, bad, None, 1)
    x, _ = random_inputs(rng, vocab=CFG['vocab'], n_bases=CFG['n_bases'], max_syllables=8)
    try:
        q.score(x)
        check(False, 'a damaged cold chunk was scored')
    except RuntimeError:
        pass
    q.close()
    # 冷尾段被截短：開檔時就拒（或讀回失敗），不 crash
    open(os.path.join(tmp, 'cuttail.qsel'), 'wb').write(raw[:-4096])
    check(not opens(os.path.join(tmp, 'cuttail.qsel')), 'a cut cold tail accepted')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lib', required=True)
    ap.add_argument('--cases', type=int, default=60)
    args = ap.parse_args()
    failures = []

    def check(cond, what):
        if not cond:
            failures.append(what)
            print('FAIL', what)
    # float32 的 0.63 略小於 manifest 的 double 0.63。即使只差一個 ULP 也可能改變補標點決定。
    p = np.array([[1, 0, 0], [1, 0, 0], [0.37, 0.63, 0]], dtype=np.float32)
    up = p.copy()
    up[2, 1] = np.nextafter(p[2, 1], np.float32(1))
    check(compare_probs(p, up, 0.63)[1:] == (1, 0), 'punctuation threshold rounding')
    swapped = p[:, [0, 2, 1]]
    check(compare_probs(p, swapped, 0.5)[1:] == (0, 1), 'punctuation label changed')
    check(compare_probs(p, swapped, 0.7)[1:] == (0, 0), 'both labels below threshold')
    for invalid in (np.nan, np.inf):
        bad = p.copy()
        bad[2, 1] = invalid
        try:
            compare_probs(p, bad, 0.63)
            check(False, 'non-finite punctuation probability accepted')
        except ValueError:
            pass
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'tiny.qsel')
        build(path)
        model = ref.load(path)
        q1, q2, q3 = (Qsel(args.lib, path, None, t) for t in (1, 2, 3))
        rng = np.random.default_rng(7)
        worst = 0.0
        for i in range(args.cases):
            x, _ = random_inputs(rng, vocab=CFG['vocab'], n_bases=CFG['n_bases'], max_syllables=12)
            if i % 10 == 9:  # a row with nothing allowed
                x['mask'] = x['mask'].copy()
                x['mask'][0, 0, x['mask'].shape[-1] // 2, :] = False
            want = ref.forward(model, x)
            got = [q.score(x) for q in (q1, q2, q3)]
            d = float(np.max(np.abs(got[0] - want) / np.maximum(1.0, np.abs(want))))
            worst = max(worst, d)
            check(d < 2e-5, f'case {i}: relative difference {d:.2e} from float64')
            check(all(np.array_equal(got[0], g) for g in got[1:]), f'case {i}: thread counts differ')
            buf = pack(x)
            for shift in (0, 3):  # aligned and unaligned buffers
                b = (ctypes.c_char * (len(buf) + shift)).from_buffer_copy(b'\0' * shift + buf)
                out = np.zeros(want.size, np.float32)
                n = ctypes.c_size_t()
                q1.lib.qsel_score_packed.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                                                     ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
                rc = q1.lib.qsel_score_packed(q1.h, ctypes.addressof(b) + shift, len(buf), out.ctypes.data, out.size,
                                              ctypes.byref(n))
                check(rc == 0 and n.value == want.size and np.array_equal(out, got[0]), f'case {i}: packed (shift {shift})')
        print(f'{args.cases} random cases, largest relative difference from float64 {worst:.2e}')
        prefix_tests(args.lib, path, check)

        weight_format_tests(args.lib, tmp, check)
        lowrank_tests(args.lib, tmp, check)

        # refused inputs
        x, _ = random_inputs(rng, vocab=CFG['vocab'], n_bases=CFG['n_bases'], max_syllables=6)
        for name, edit in (('id', lambda y: y['ids'].__setitem__((0, 0), CFG['vocab'])),
                           ('base', lambda y: y['bases'].__setitem__((0, 0), -1)),
                           ('proj_pos', lambda y: y['proj_pos'].__setitem__(0, y['ids'].shape[1])),
                           ('target id', lambda y: y['target_ids'].__setitem__((0, 0), 10 ** 6))):
            y = {k: v.copy() for k, v in x.items()}
            edit(y)
            arrs = {n: np.ascontiguousarray(y[n], dtype=np.uint8 if n == 'mask' else np.int64) for n in NAMES}
            R, N = arrs['target_ids'].shape
            inp = Inputs(arrs['ids'].shape[-1], arrs['proj_pos'].shape[0], R, N, *[arrs[n].ctypes.data for n in NAMES])
            out = np.zeros(R, np.float32)
            check(q1.lib.qsel_score(q1.h, ctypes.byref(inp), out.ctypes.data) == 3, f'bad {name} accepted')
        buf = pack(x)
        out = np.zeros(64, np.float32)
        short = ctypes.create_string_buffer(buf[:-1], len(buf) - 1)
        check(q1.lib.qsel_score_packed(q1.h, ctypes.addressof(short), len(buf) - 1, out.ctypes.data, 64, None) == 3,
              'short packed buffer accepted')
        for q in (q1, q2, q3):
            q.close()

        # damaged files
        raw = open(path, 'rb').read()
        hdr_len = int.from_bytes(raw[12:16], 'little')
        # Keep the checksum valid so the dimension check runs under UBSan.
        bad_heads = bytearray(raw)
        struct.pack_into('<I', bad_heads, 104 + 8, 0x7fffffff)
        struct.pack_into('<I', bad_heads, 16, 0)
        struct.pack_into('<I', bad_heads, 16, zlib.crc32(bad_heads[:hdr_len]))
        for name, bad in (('oversized head count', bad_heads),
                          ('header byte', raw[:200] + bytes([raw[200] ^ 1]) + raw[201:]),
                          ('truncated data', raw[:-100]),
                          ('magic', b'X' + raw[1:])):
            p = os.path.join(tmp, 'bad.qsel')
            open(p, 'wb').write(bad)
            try:
                Qsel(args.lib, p, None, 1)
                check(False, f'{name} accepted')
            except RuntimeError:
                pass
        # header-only file with the data beside it
        cfg_tab = raw[:hdr_len]
        h = bytearray(cfg_tab)
        struct.pack_into('<Q', h, 24, 0)
        struct.pack_into('<I', h, 16, 0)
        struct.pack_into('<I', h, 16, zlib.crc32(bytes(h)) & 0xffffffff)
        hp, dp = os.path.join(tmp, 'tiny.qselh'), os.path.join(tmp, 'tiny.data')
        open(hp, 'wb').write(h)
        open(dp, 'wb').write(raw[conv.DATA_ALIGN:])
        qs = Qsel(args.lib, hp, dp, 2)
        x, _ = random_inputs(rng, vocab=CFG['vocab'], n_bases=CFG['n_bases'], max_syllables=8)
        qa = Qsel(args.lib, path, None, 2)
        check(np.array_equal(qs.score(x), qa.score(x)), 'header-only file differs')
        qs.close()
        qa.close()
    print('ok' if not failures else f'{len(failures)} failures')
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
