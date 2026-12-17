#!/usr/bin/env python3
"""同一個模型的兩個 qsel 檔（例如 f32 與 --weights f16）逐題比對分數。

  python3 -I qsel_weights_check.py --lib build/qsel/libqsel.so --base select-f32.qsel --test select-f16.qsel [--cases 300]

只用隨機的合法請求（qsel_parity.random_inputs，不含任何真人輸入）。每題報：
  - 候選分數的最大差、相對差（--test 檔對 --base 檔）；
  - 首選（分數最高的候選）是否相同；
  - 對 float64 參考（qsel_reference，由 --test 檔還原的權重算）的相對差，確認差異來自權重的存放而不是核心。
最後印出彙總；--max-rel 與 --max-flips 超過就以非 0 結束（預設 f16 版：對 f64 參考 2e-5）。
需要 numpy。
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qsel_reference as ref  # noqa: E402
from qsel_parity import Qsel, random_inputs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lib', required=True)
    ap.add_argument('--base', required=True, help='基準的 qsel 檔（f32）')
    ap.add_argument('--test', required=True, help='要檢查的 qsel 檔')
    ap.add_argument('--cases', type=int, default=300)
    ap.add_argument('--seed', type=int, default=20261217)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--ref-cases', type=int, default=20, help='其中幾題另外對 float64 參考算（慢）')
    ap.add_argument('--max-rel-ref', type=float, default=2e-5)
    ap.add_argument('--max-flips', type=int, default=0)
    ap.add_argument('--tie', type=float, default=1e-2, help='第一、二名分差在此以內算近平手')
    args = ap.parse_args()
    base, test = Qsel(args.lib, args.base, None, args.threads), Qsel(args.lib, args.test, None, args.threads)
    model = ref.load(args.test) if args.ref_cases else None
    rng = np.random.default_rng(args.seed)
    flips, worst_abs, worst_rel, worst_ref = 0, 0.0, 0.0, 0.0
    topk_changes, near_ties, min_gap = 0, 0, float('inf')
    for i in range(args.cases):
        x, _ = random_inputs(rng)
        a, b = base.score(x), test.score(x)
        d = np.abs(b.astype(np.float64) - a)
        worst_abs, worst_rel = max(worst_abs, float(d.max())), max(worst_rel, float((d / np.maximum(1.0, np.abs(a))).max()))
        k = min(3, len(a))
        if len(a) > 1:
            # 前 k 名（含次序）有變動；以及第一名與第二名的分差在 --tie 以內的題數（這種題最容易翻）
            if list(np.argsort(-a, kind='stable')[:k]) != list(np.argsort(-b, kind='stable')[:k]):
                topk_changes += 1
            sa = np.sort(a)[::-1]
            gap = float(sa[0] - sa[1])
            min_gap = min(min_gap, gap)
            if gap <= args.tie:
                near_ties += 1
        if int(np.argmax(a)) != int(np.argmax(b)):
            flips += 1
            sa2 = np.sort(a)[::-1]
            print(f'case {i}: first choice differs; f32 top-2 gap {float(sa2[0] - sa2[1]):.3e}, '
                  f'max |f16 - f32| in this case {float(d.max()):.3e}, '
                  f'gap < 2*max diff: {bool(sa2[0] - sa2[1] < 2 * d.max())}')
        if i < args.ref_cases:
            want = ref.forward(model, x)
            worst_ref = max(worst_ref, float(np.max(np.abs(b - want) / np.maximum(1.0, np.abs(want)))))
    print(f'{args.cases} cases (seed {args.seed}, {args.threads} thread(s)): '
          f'max |diff| {worst_abs:.3e}, max relative {worst_rel:.3e}, first-choice flips {flips}, '
          f'max relative difference from the float64 reference of the test file {worst_ref:.3e} ({args.ref_cases} cases)')
    # 0 翻的 95% 單側上界（Clopper-Pearson，0 事件：1-0.05^(1/n)）
    ub = 1 - 0.05 ** (1.0 / args.cases) if flips == 0 else float('nan')
    print(f'top-{min(3, 3)} order changes {topk_changes}, near-tie cases (gap <= {args.tie:g}) {near_ties}, '
          f'smallest top-2 gap {min_gap:.3e}, flip-rate 95% upper bound {ub:.4%}')
    ok = flips <= args.max_flips and worst_ref <= args.max_rel_ref
    print('ok' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
