#!/usr/bin/env python3
"""E4B11 的量化步驟：由 hessians.npz（qsel_e4_calib.py）與 model.onnx 產生 E4 權重包，交給 `0c-qsel -weights e4 -e4-pack`。

  python3 -I qsel_e4_quant.py --model model.onnx --hessians hessians.npz --out hidden.e4pack [--bits 11]
  python3 -I qsel_e4_quant.py --selftest

做法（每個隱藏層 MatMul 權重，轉成 [輸出列][輸入維]，每列每 64 個輸入維一塊）：
 1. 位寬分配：每塊可選 2..12 位整數（另加 16 位 f16 原樣）。塊的誤差＝Σ w_j·(Δ)²，w_j＝(1−a)+a·h_j／mean(h)（a＝0.5，
    h_j＝H 的對角線，輸入維 j 的二次矩）；尺度＝absmax·c／L 取 f16，c 在 0.5..1.0（≥9 位只用 1.0）挑誤差最小的。
    用一個拉格朗日乘子對全體塊的「位元數（含每塊 16 位元的尺度）」做二分，使平均位寬（不含尺度）達到 --bits。
 2. 逐欄誤差補償（GPTQ 式）：H 加 1% 平均對角線的阻尼；依輸入維順序量化，每欄的量化誤差經 H⁻¹ 的 Cholesky 上三角
    補到後面的欄；每 64 欄的群首用當下的值定尺度。
 3. 打包：qsel_e4_ref.encode。輸出表與輸入嵌入不在這裡（它們是 f16）；head_dense、norm、bias 也不動。
全程 float64 與 numpy，無亂數；同樣的 H 與 model.onnx 在同一組 numpy 下得到同樣的位元組。
"""
import argparse
import hashlib
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qsel_e4_ref as e4  # noqa: E402

BS = 64
OPTS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16]
BLEND = 0.5
DAMP = 0.01


def quant_blocks(x, bits, c):
    """x：(..., 64)；bits、c：與 x 的前綴同形。回傳 (還原值, 整數碼, f16 尺度)；16 位的塊還原成 f16 原樣（碼與尺度為 0）。"""
    L = (2.0 ** (bits - 1) - 1)[..., None]
    fp = (bits == 16)[..., None]
    s = np.abs(x).max(-1, keepdims=True) * c[..., None]
    s[s == 0] = 1
    sc = (s / L).astype(np.float16).astype(np.float64)
    sc[sc == 0] = 1e-8
    qi = np.clip(np.round(x / sc), -L, L)
    return np.where(fp, x.astype(np.float16).astype(np.float64), qi * sc)


def table(a, h):
    """a：(rows, cols) 權重（輸出列 × 輸入維）；h：(cols,) 輸入維的二次矩。回傳每塊每種位寬的誤差與最佳 c，以及每塊的值數。"""
    rows, cols = a.shape
    nb = cols // BS
    B = a.astype(np.float32).reshape(rows, nb, BS)
    hw = ((1 - BLEND) + BLEND * h / h.mean()).astype(np.float32)
    Wb = np.broadcast_to(hw.reshape(1, nb, BS), B.shape)
    E = np.zeros((rows, nb, len(OPTS)), np.float64)
    Cc = np.ones((rows, nb, len(OPTS)), np.float32)

    def quant(b, bits, c):
        if bits == 16:
            return b.astype(np.float16).astype(np.float32)
        L = 2 ** (bits - 1) - 1
        s = np.abs(b).max(-1, keepdims=True) * c
        s[s == 0] = 1
        sc = (s / L).astype(np.float16).astype(np.float32)
        sc[sc == 0] = 1e-8
        return np.clip(np.round(b / sc), -L, L) * sc
    for k, bits in enumerate(OPTS):
        grid = [1.0] if bits >= 9 else [round(0.5 + 0.05 * i, 2) for i in range(11)]
        best, bc = None, None
        for c in grid:
            e = (Wb * (B - quant(B, bits, c)) ** 2).sum(-1, dtype=np.float64)
            if best is None:
                best, bc = e, np.full(e.shape, c, np.float32)
            else:
                u = e < best
                best, bc = np.where(u, e, best), np.where(u, c, bc)
        E[:, :, k], Cc[:, :, k] = best, bc
    return E, Cc


def assign(tables, target):
    """所有塊共用一個乘子 λ：每塊選 argmin(誤差 + λ·位元數)；二分到平均位寬 ≤ target。"""
    bits_arr = np.array(OPTS, float)
    cost = BS * bits_arr + np.array([0 if b == 16 else 16 for b in OPTS], float)
    Es = {n: E.reshape(-1, len(OPTS)) for n, (E, _) in tables.items()}
    nw = sum(E.shape[0] * BS for E in Es.values())

    def pick(lam):
        return {n: np.argmin(E + lam * cost[None, :], 1) for n, E in Es.items()}

    def meanbits(sel):
        return sum(bits_arr[s].sum() * BS for s in sel.values()) / nw
    lo, hi = 1e-30, (1e3 * max(float(E.max()) for E in Es.values()) + 1.0) / float(cost.min())
    for _ in range(200):
        mid = (lo * hi) ** 0.5
        if meanbits(pick(mid)) > target:
            lo = mid
        else:
            hi = mid
    sel = pick(hi)
    return {n: (s.reshape(tables[n][0].shape[:2]),
                np.take_along_axis(tables[n][1], s.reshape(tables[n][0].shape[:2])[:, :, None], 2)[:, :, 0])
            for n, s in sel.items()}, meanbits(sel)


def gptq(W, Hm, bits, cc):
    """逐欄誤差補償；W：(rows, cols)；bits、cc：(rows, cols/64)。回傳 (整數碼, f16 尺度, f16 原樣值)。"""
    rows, cols = W.shape
    W = W.astype(np.float64).copy()
    Hm = Hm.astype(np.float64).copy()
    dead = np.diag(Hm) <= 1e-12
    Hm[dead, dead] = 1.0
    Hm[np.diag_indices(cols)] += DAMP * np.mean(np.diag(Hm))
    U = np.linalg.cholesky(np.linalg.inv(Hm)).T
    q = np.zeros((rows, cols), np.int32)
    sc = np.zeros((rows, cols // BS), np.float16)
    fp = np.zeros((rows, cols), np.float16)
    for j in range(cols):
        g = j // BS
        if j % BS == 0:
            b = bits[:, g].astype(np.int64)
            Lc = 2.0 ** (b - 1) - 1
            S = np.abs(W[:, g * BS:(g + 1) * BS]).max(1) * cc[:, g]
            S[S == 0] = 1
            S = (S / Lc).astype(np.float16).astype(np.float64)
            S[S == 0] = 1e-8
            isfp = b == 16
        w = W[:, j]
        qi = np.clip(np.round(w / S), -Lc, Lc)
        v = np.where(isfp, w.astype(np.float16).astype(np.float64), qi * S)
        q[:, j] = np.where(isfp, 0, qi)
        fp[:, j] = np.where(isfp, v, 0)
        if j % BS == 0:
            sc[:, g] = np.where(isfp, 0, S)
        if j < cols - 1:
            W[:, j + 1:] -= np.outer((w - v) / U[j, j], U[j, j + 1:])
    return q, sc, fp


def build(model, hess, target):
    import onnx
    from onnx import numpy_helper as nh
    inits = {t.name: t for t in model.graph.initializer}
    names = sorted(hess.files if hasattr(hess, 'files') else hess)
    mats, tables = {}, {}
    for n in names:
        a = nh.to_array(inits[n]).T.copy()  # ONNX の [in, out] → [out][in]
        mats[n] = a
        tables[n] = table(a, np.diag(hess[n]))
    plan, mean = assign(tables, target)
    out = {}
    for n in names:
        bi = np.array(OPTS)[plan[n][0]]
        q, sc, fp = gptq(mats[n], hess[n], bi, plan[n][1].astype(np.float64))
        out[n] = (q, sc, bi, fp)
    return out, mean


def write_pack(path, model_bytes, tensors):
    out = bytearray(b'QSELE4P1' + hashlib.sha256(model_bytes).digest() + struct.pack('<I', len(tensors)))
    total = 0
    for n in sorted(tensors):
        q, sc, bits, fp = tensors[n]
        data, off = e4.encode(q, sc, bits, fp)
        nb = n.encode()
        out += struct.pack('<I', len(nb)) + nb + struct.pack('<IIQ', q.shape[0], q.shape[1], len(data)) + data + off.astype('<u4').tobytes()
        total += len(data) + off.nbytes
    with open(path, 'wb') as f:
        f.write(out)
    return total


def selftest():
    """小矩陣：補償的誤差（以 H 加權）不大於逐值就近捨入；打包後解回來與量化值逐位元相同。"""
    rng = np.random.default_rng(5)
    rows, cols = 24, 128
    X = rng.standard_normal((400, cols)) * rng.uniform(0.2, 2.0, cols)
    H = X.T @ X / len(X)
    W = rng.standard_normal((rows, cols)) * 0.2
    tab = {'w': table(W, np.diag(H))}
    plan, mean = assign(tab, 6.0)
    assert mean <= 6.0 and mean > 5.0, mean
    bits, c = np.array(OPTS)[plan['w'][0]], plan['w'][1].astype(np.float64)
    q, sc, fp = gptq(W, H, bits, c)
    deq = np.where(np.repeat(bits, BS, 1) == 16, fp.astype(np.float64), q * np.repeat(sc, BS, 1).astype(np.float64))
    rtn = np.empty_like(W)
    for r in range(rows):
        for g in range(cols // BS):
            sl = slice(g * BS, (g + 1) * BS)
            rtn[r, sl] = quant_blocks(W[r, sl][None], np.array([bits[r, g]]), c[r:r + 1, g])[0]
    err = lambda D: float(np.einsum('ij,jk,ik->', W - D, H, W - D))
    assert err(deq) <= err(rtn) * 1.0001, (err(deq), err(rtn))
    data, off = e4.encode(q, sc, bits, fp)
    assert np.array_equal(e4.decode(data, off, cols), deq.astype(np.float32))
    print('selftest ok: mean bits %.3f, weighted error %.3e (rtn %.3e)' % (mean, err(deq), err(rtn)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model')
    ap.add_argument('--hessians')
    ap.add_argument('--out')
    ap.add_argument('--bits', type=float, default=11.0)
    ap.add_argument('--selftest', action='store_true')
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    import onnx
    raw = open(args.model, 'rb').read()
    model = onnx.load_from_string(raw)
    tensors, mean = build(model, np.load(args.hessians), args.bits)
    total = write_pack(args.out, raw, tensors)
    print(len(tensors), 'tensors, mean bits %.3f, %.2f MB' % (mean, total / 1e6))


if __name__ == '__main__':
    sys.exit(main())
