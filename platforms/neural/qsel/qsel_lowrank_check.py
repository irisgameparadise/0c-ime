#!/usr/bin/env python3
"""低秩檔的區間分數對精確分數：同一個模型的 f16 檔（--base）與 -lowrank 檔（--test）。

  python3 -I qsel_lowrank_check.py --lib build/libqsel.so --base select-f16.qsel --test select-f16-lowrank.qsel [--cases 300]

隨機合法請求（qsel_parity.random_inputs，沒有真人輸入）：
  - 低秩檔的 qsel_score（精確路徑）與 f16 檔逐位元相同；
  - qsel_score_bounds 的 [lo, hi] 包住 f16 檔的分數（QSEL_DISK=ssd 強制啟用低秩；沒有這份建置的 exp／log 常數時
    區間是 (-inf, +inf)，這樣不算通過，會報告）；
  - 設 QSEL_EPS_SCALE（只有 -DQSEL_TEST_HOOKS 的建置認）把誤差縮小後，必須抓到包不住的題，否則這個檢查本身無效。
最後印出區間寬度統計。需要 numpy。
"""
import argparse
import ctypes
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qsel_parity import Qsel, random_inputs  # noqa: E402

FMT_LOWRANK, FMT_LOWRANK_ON = 0x10, 0x20


def setenv(key, value):
    """環境變數也要讓函式庫自己的 C 執行期看到（MinGW 建的 DLL 用 msvcrt，跟 Python 的 ucrt 是兩份環境）。"""
    if value is None:
        os.environ.pop(key, None)
    else:
        os.environ[key] = value
    if os.name == 'nt':
        ctypes.cdll.msvcrt._putenv(f'{key}={value or ""}'.encode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lib', required=True)
    ap.add_argument('--base', required=True)
    ap.add_argument('--test', required=True)
    ap.add_argument('--cases', type=int, default=300)
    ap.add_argument('--seed', type=int, default=20261217)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--mutate', type=float, action='append', default=None, help='也跑一輪 QSEL_EPS_SCALE=這個值，要求抓到包不住的題（可重複）')
    args = ap.parse_args()
    setenv('QSEL_DISK', 'ssd')
    base, low = Qsel(args.lib, args.base, None, args.threads), Qsel(args.lib, args.test, None, args.threads)
    fmt = low.format()
    if not fmt & FMT_LOWRANK or not fmt & FMT_LOWRANK_ON:
        print(f'FAIL: --test file is not a lowrank file in use (qsel_format 0x{fmt:x})')
        return 1
    rng = np.random.default_rng(args.seed)
    cases = [random_inputs(rng)[0] for _ in range(args.cases)]
    bad = open_ended = 0
    widths = []
    for i, x in enumerate(cases):
        s, e = base.score(x), low.score(x)
        if s.tobytes() != e.tobytes():
            print(f'case {i}: exact path differs from the f16 file')
            return 1
        lo, hi = low.bounds(x)
        if not np.all(np.isfinite(lo) & np.isfinite(hi)):
            open_ended += 1
            continue
        if not np.all((lo <= s) & (s <= hi)):
            bad += 1
            print(f'case {i}: score outside [lo, hi]: {s} {lo} {hi}')
        widths.append(float(np.max(hi - lo)))
    print(f'{args.cases} cases: exact path bit-identical; {bad} outside the interval, {open_ended} undecidable (-inf, +inf)')
    if widths:
        w = np.array(widths)
        print(f'interval width (max over candidates): median {np.median(w):.3g}, p90 {np.percentile(w, 90):.3g}, max {w.max():.3g}')
    ok = bad == 0 and open_ended < args.cases
    for scale in args.mutate or []:
        setenv('QSEL_EPS_SCALE', str(scale))
        low2 = Qsel(args.lib, args.test, None, args.threads)
        caught = 0
        for x in cases:
            lo, hi = low2.bounds(x)
            s = base.score(x)
            if not np.all((lo <= s) & (s <= hi)):
                caught += 1
        print(f'mutation QSEL_EPS_SCALE={scale}: {caught} of {args.cases} cases outside the interval (must be > 0)')
        ok = ok and caught > 0
    setenv('QSEL_EPS_SCALE', None)
    print('ok' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
