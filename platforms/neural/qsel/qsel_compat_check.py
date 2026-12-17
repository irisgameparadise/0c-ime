#!/usr/bin/env python3
"""與原版（舊讀取器）的相容檢查。

  python3 -I qsel_compat_check.py --old-lib <原版 libqsel> --new-lib <本樹 libqsel> \
      --f32 select-f32.qsel --f16 select-f16.qsel [--extra select-f16-lowrank.qsel ...]

  1. 預設（f32）檔：舊讀取器與新讀取器都能開，同一題兩邊分數逐位元相同。
  2. 含新 dtype 的檔（--f16、--extra）：新讀取器能開；舊讀取器必須明確拒絕（qsel_open 非 0，
     且不是開了再算出錯的分數）。
  3. 另用 --f32 與 --f16 的檔頭 SHA-256 欄位確認：f32 檔仍是 version 2，其餘是 version 3。
需要 numpy。任何一項不符以非 0 結束。
"""
import argparse
import ctypes
import hashlib
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qsel_parity import Qsel, random_inputs  # noqa: E402


def version(path):
    with open(path, 'rb') as f:
        return struct.unpack('<I', f.read(12)[8:12])[0]


QSEL_EFORMAT = 2


def open_rc(lib, path):
    """qsel_open 的回傳碼（0 成功）。舊讀取器的拒絕必須是 QSEL_EFORMAT；ENOMEM／EIO 不算拒讀證據。"""
    L = ctypes.CDLL(lib)
    L.qsel_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
    h = ctypes.c_void_p()
    rc = L.qsel_open(path.encode(), None, 1, ctypes.byref(h))
    if rc == 0:
        L.qsel_close.argtypes = [ctypes.c_void_p]
        L.qsel_close(h)
    return rc


def sha(path):
    d = hashlib.sha256()
    with open(path, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            d.update(c)
    return d.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--old-lib', required=True)
    ap.add_argument('--new-lib', required=True)
    ap.add_argument('--f32', required=True)
    ap.add_argument('--f16', required=True)
    ap.add_argument('--extra', nargs='*', default=[])
    ap.add_argument('--cases', type=int, default=50)
    ap.add_argument('--orig-f32', help='原版（0ee4f3c）轉檔器對同一個 model.onnx 轉出的檔：本樹預設 f32 輸出必須整檔 sha256 相同')
    ap.add_argument('--f16-again', help='同一個 model.onnx 再轉一次 -weights f16 的檔：必須與 --f16 整檔 sha256 相同')
    args = ap.parse_args()
    bad = 0
    if version(args.f32) != 2:
        print(f'FAIL: default f32 file is version {version(args.f32)}, want 2')
        bad += 1
    old, new = Qsel(args.old_lib, args.f32, None, 1), Qsel(args.new_lib, args.f32, None, 1)
    rng = np.random.default_rng(7)
    for i in range(args.cases):
        x, _ = random_inputs(rng)
        if old.score(x).tobytes() != new.score(x).tobytes():
            print(f'FAIL: case {i}: old and new readers differ on the f32 file')
            bad += 1
            break
    else:
        print(f'f32 file: version 2, old and new readers bit-identical on {args.cases} cases')
    for p in [args.f16] + args.extra:
        v = version(p)
        Qsel(args.new_lib, p, None, 1)  # 新讀取器必須能開
        rc = open_rc(args.old_lib, p)
        if rc == QSEL_EFORMAT:
            print(f'{os.path.basename(p)}: version {v}; new reader opens it; old reader qsel_open returns QSEL_EFORMAT (2)')
        else:
            print(f'FAIL: old reader qsel_open({p}) returned {rc}, want QSEL_EFORMAT (2)')
            bad += 1
        if v < 3:
            print(f'FAIL: {p} carries new dtypes but is version {v}')
            bad += 1
    if args.orig_f32:
        a, c = sha(args.orig_f32), sha(args.f32)
        print(f'default f32 output sha256 {c} vs original converter {a}: ' + ('same' if a == c else 'DIFFERENT'))
        bad += a != c
    if args.f16_again:
        a, c = sha(args.f16), sha(args.f16_again)
        print(f'f16 conversion twice: {a} vs {c}: ' + ('same' if a == c else 'DIFFERENT'))
        bad += a != c
    print('ok' if not bad else 'FAIL')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
