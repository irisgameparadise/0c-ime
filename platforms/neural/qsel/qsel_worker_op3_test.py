#!/usr/bin/env python3
"""0c-neural 動作 3（區間分數）的線路測試。

  python3 -I qsel_worker_op3_test.py --worker 0c-neural --model model.qsel [--old] [--cases 20]

新 worker：動作 3 的回覆 R 等於請求列數、lo[i] <= 動作 1 的分數 <= hi[i]、lo==hi 的列與動作 1 逐位元相同、
壞輸入得 EINPUT 且 worker 續服務。--old（原版 worker）：動作 3 得 EINPUT 且續服務，緊接著的動作 1 仍可用。
每一種都要求回覆序號與請求相同。需要 numpy。任何一項不符以非 0 結束。
"""
import argparse
import os
import struct
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qsel_parity import random_inputs  # noqa: E402


def pack(x):
    parts = [np.ascontiguousarray(x[n], dtype=np.int64).tobytes() for n in ['ids', 'bases', 'tones', 'types', 'positions']]
    parts += [np.ascontiguousarray(x[n], dtype=np.int64).tobytes() for n in ['proj_pos', 'target_node', 'target_ids']]
    parts.append(np.ascontiguousarray(x['mask'], dtype=np.uint8).tobytes())
    L, P = x['ids'].shape[-1], x['proj_pos'].shape[0]
    R, N = x['target_ids'].shape
    return struct.pack('<4q', L, P, R, N) + b''.join(parts), R


class Worker:
    def __init__(self, exe, model):
        self.p = subprocess.Popen([exe, '--model', model, '--threads', '1'], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.seq = 0
        ready = self.frame()
        assert ready[:8] == b'0CNEURAL', ready[:8]

    def frame(self):
        n = struct.unpack('<I', self.p.stdout.read(4))[0]
        return self.p.stdout.read(n)

    def call(self, op, body):
        self.seq += 1
        self.p.stdin.write(struct.pack('<IIB', len(body) + 5, self.seq, op) + body)
        self.p.stdin.flush()
        r = self.frame()
        seq, status = struct.unpack('<IB', r[:5])
        assert seq == self.seq, f'reply seq {seq} != {self.seq}'
        return status, r[5:]

    def close(self):
        self.p.stdin.close()
        self.p.wait(30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--old', action='store_true')
    ap.add_argument('--cases', type=int, default=20)
    args = ap.parse_args()
    w = Worker(args.worker, args.model)
    rng = np.random.default_rng(3)
    bad = 0
    nexact = ntotal = 0
    for i in range(args.cases):
        x, _ = random_inputs(rng)
        body, R = pack(x)
        s1, b1 = w.call(1, body)
        assert s1 == 0 and struct.unpack('<I', b1[:4])[0] == R
        sc = np.frombuffer(b1[4:], np.float32)
        s3, b3 = w.call(3, body)
        if args.old:
            if s3 != 3:
                print(f'FAIL case {i}: old worker answered op 3 with status {s3}')
                bad += 1
            continue
        if s3 != 0 or struct.unpack('<I', b3[:4])[0] != R or len(b3) != 4 + 8 * R:
            print(f'FAIL case {i}: op 3 status {s3}, {len(b3)} bytes')
            bad += 1
            continue
        lo, hi = np.frombuffer(b3[4:4 + 4 * R], np.float32), np.frombuffer(b3[4 + 4 * R:], np.float32)
        if not (np.all(lo <= sc) and np.all(sc <= hi) and np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
            print(f'FAIL case {i}: interval does not contain the score')
            bad += 1
        ex = lo == hi
        nexact += int(ex.sum())
        ntotal += R
        if not np.array_equal(lo[ex].view(np.uint32), sc[ex].view(np.uint32)):
            print(f'FAIL case {i}: exact rows differ from op 1 bit patterns')
            bad += 1
    # 壞輸入：EINPUT，且 worker 續服務
    s3, _ = w.call(3, b'\x00' * 7)
    s1, _ = w.call(1, pack(random_inputs(rng)[0])[0])
    if s3 != 3 or s1 != 0:
        print(f'FAIL: bad op-3 body gave status {s3}, then op 1 gave {s1}')
        bad += 1
    w.close()
    print(('old worker: op 3 refused with EINPUT, op 1 still served' if args.old else
           f'op 3: {args.cases} cases, {nexact}/{ntotal} rows exact') + (' ok' if not bad else ' FAIL'))
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
