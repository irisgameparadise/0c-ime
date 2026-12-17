#!/usr/bin/env python3
"""E4B11 的校準步驟：在一批真實的模型輸入上跑 model.onnx，累加每個隱藏層 MatMul 權重的輸入二次矩 H = XᵀX / 列數。

  python3 -I qsel_e4_calib.py --model model.onnx --inputs inputs.npz --out hessians.npz [--threads 2]

inputs.npz 是一批請求的模型輸入：鍵是 "<第幾筆>|<輸入名>"（輸入名見 qsel_convert.INPUTS），值是 numpy 陣列，
也就是引擎送給 model.onnx 的那些張量（qsel_parity.py 的 fixtures 是同一種東西）。校準用的請求怎麼來見 README 的「E4B11」一節。
輸出 hessians.npz：鍵是 MatMul 權重的初始值名稱，值是 float64 的 (in, in) 矩陣。
需要 numpy、onnx、onnxruntime。結果與 onnxruntime 的版本、執行緒數有關（浮點加總順序），重現時請記下。
"""
import argparse
import re
import sys

import numpy as np
import onnx
import onnxruntime as ort


def hidden_weights(model):
    """隱藏層的線性權重：MatMul 的第二個輸入是 2 維 float 初始值（至少 1000 個元素）。回傳 {權重名: 第一個輸入的張量名}。"""
    inits = {t.name: t for t in model.graph.initializer}
    out = {}
    for n in model.graph.node:
        if n.op_type == 'MatMul' and len(n.input) == 2 and n.input[1] in inits:
            t = inits[n.input[1]]
            if t.data_type == 1 and len(t.dims) == 2 and t.dims[0] * t.dims[1] >= 1000:
                out[n.input[1]] = n.input[0]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--inputs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--threads', type=int, default=2)
    args = ap.parse_args()
    model = onnx.load(args.model)
    cap = hidden_weights(model)
    ins = sorted(set(cap.values()))
    for name in ins:
        model.graph.output.append(onnx.helper.make_tensor_value_info(name, 1, None))
    opt = ort.SessionOptions()
    opt.intra_op_num_threads, opt.inter_op_num_threads = args.threads, 1
    opt.add_session_config_entry('session.intra_op.allow_spinning', '0')
    sess = ort.InferenceSession(model.SerializeToString(), sess_options=opt, providers=['CPUExecutionProvider'])
    z = np.load(args.inputs)
    reqs = {}
    for k in z.files:
        i, name = k.split('|', 1)
        reqs.setdefault(int(i), {})[name] = z[k]
    acc, cnt = {}, {n: 0 for n in ins}
    for i in sorted(reqs):
        o = sess.run(None, reqs[i])
        for k, name in enumerate(ins):
            x = o[1 + k].astype(np.float64)
            x = x.reshape(-1, x.shape[-1])
            acc[name] = x.T @ x if name not in acc else acc[name] + x.T @ x
            cnt[name] += x.shape[0]
    np.savez(args.out, **{w: acc[a] / cnt[a] for w, a in cap.items()})
    print(len(cap), 'weights,', len(reqs), 'requests')


if __name__ == '__main__':
    sys.exit(main())
