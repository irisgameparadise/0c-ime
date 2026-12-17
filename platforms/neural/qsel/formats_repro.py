#!/usr/bin/env python3
"""重現四種權重格式（A f16、B f16＋低秩、C E4B11、D E4B11＋低秩）的轉檔、比對與量速。

  python3 -I platforms/neural/qsel/formats_repro.py --model models/upstream/select/model.onnx --work build/formats

步驟（每一步獨立，可用 --steps 選）：
  convert  建 0c-qsel；把 model.onnx 轉成 f32（基準）、A、B、C、D 五個 qsel 檔。
           C、D 要 E4 權重包：給 --e4-pack，或不給（用 e4-calib/ 的輸入重跑 qsel_e4_calib → qsel_e4_quant，要 onnxruntime、numpy）。
  build    用 $CC（預設 cc）建 libqsel 與 qsel_bench（x86-64 兩份實作＋分派，同 Makefile）。
  check    每種格式對 f32 逐題比對分數（qsel_weights_check.py：隨機合法請求、首選翻轉數、對 float64 參考的相對差）。
  bench    單執行緒量 p50／p95 與記憶體（qsel_bench）；需要 onnxruntime 先錄案例檔。--cases-file 可改用現成案例檔。
  size     五個檔的大小。
最後印一張彙總表。只用隨機合法請求與 repo 內的公開資料，不含真人輸入。
需要：go、cc、python3；check／bench／重跑 E4 另需 numpy（bench 與重跑 E4 另需 onnxruntime、onnx）。
"""
import argparse
import os
import platform
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
EXE = '.exe' if os.name == 'nt' else ''
FORMATS = [  # 名稱, 轉檔旗標, 說明
    ('f32', [], '原版 f32（基準）'),
    ('A', ['-weights', 'f16'], 'f16'),
    ('B', ['-weights', 'f16', '-lowrank'], 'f16＋低秩篩'),
    ('C', ['-weights', 'e4'], 'E4B11'),
    ('D', ['-weights', 'e4', '-lowrank'], 'E4B11＋低秩篩'),
]


def run(cmd, **kw):
    print('>', ' '.join(str(c) for c in cmd), flush=True)
    return subprocess.run([str(c) for c in cmd], check=True, **kw)


def out_of(cmd, **kw):
    print('>', ' '.join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kw)
    print(r.stdout, end='')
    return r.stdout


def convert(a):
    conv = os.path.join(a.work, '0c-qsel' + EXE)
    run(['go', 'build', '-o', conv, './cmd/0c-qsel'], cwd=ROOT)
    pack = a.e4_pack
    if not pack:
        pack = os.path.join(a.work, 'hidden.e4pack')
        hess = os.path.join(a.work, 'hessians.npz')
        run([sys.executable, '-I', os.path.join(HERE, 'qsel_e4_calib.py'), '--model', a.model,
             '--inputs', os.path.join(HERE, 'e4-calib', 'calib-inputs.npz'), '--out', hess])
        run([sys.executable, '-I', os.path.join(HERE, 'qsel_e4_quant.py'), '--model', a.model, '--hessians', hess, '--out', pack])
    for name, flags, _ in FORMATS:
        extra = ['-e4-pack', pack] if '-weights' in flags and flags[flags.index('-weights') + 1] == 'e4' else []
        run([conv, '-model', a.model] + flags + extra + ['-out', os.path.join(a.work, name + '.qsel')])


def build(a):
    b = os.path.join(a.work, 'build')
    os.makedirs(b, exist_ok=True)
    cflags = os.environ.get('CFLAGS', '-O3').split() + ['-std=c11', '-Wall', '-Wextra']
    fpic = [] if os.name == 'nt' else ['-fPIC']
    cc = a.cc
    machine = platform.machine().lower()
    x86 = machine in ('x86_64', 'amd64')
    objs = []

    def obj(name, src, extra):
        o = os.path.join(b, name + '.o')
        run([cc] + cflags + fpic + extra + ['-c', '-o', o, os.path.join(HERE, src)])
        objs.append(o)

    if x86:
        obj('qsel_base', 'qsel.c', ['-DQSEL_VARIANT=base'])
        obj('qsel_avx2', 'qsel.c', ['-mavx2', '-mfma', '-mf16c', '-DQSEL_VARIANT=avx2'])
        obj('qsel_dispatch', 'qsel_dispatch.c', [])
    else:
        obj('qsel', 'qsel.c', [])
    obj('qsel_lowrank', 'qsel_lowrank.c', [])
    obj('qsel_disk', 'qsel_disk.c', [])
    libs = ['-lm'] if os.name == 'nt' else ['-lm', '-lpthread']
    ext = {'nt': '.dll', 'posix': '.dylib' if sys.platform == 'darwin' else '.so'}[os.name]
    run([cc] + cflags + fpic + ['-shared', '-o', os.path.join(b, 'libqsel' + ext)] + objs + libs)
    run([cc] + cflags + ['-o', os.path.join(b, 'qsel_bench' + EXE), os.path.join(HERE, 'qsel_bench.c')] + objs + libs)
    return os.path.join(b, 'libqsel' + ext)


def lib_path(a):
    for ext in ('.dll', '.so', '.dylib'):
        p = os.path.join(a.work, 'build', 'libqsel' + ext)
        if os.path.exists(p):
            return p
    sys.exit('找不到 libqsel；先跑 build 步驟')


def check(a, res):
    lib = lib_path(a)
    base = os.path.join(a.work, 'f32.qsel')
    for name, _, _ in FORMATS[1:]:
        cmd = [sys.executable, '-I', os.path.join(HERE, 'qsel_weights_check.py'), '--lib', lib, '--base', base,
               '--test', os.path.join(a.work, name + '.qsel'), '--cases', a.cases]
        r = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print(f'--- {name}\n{r.stdout}')
        lines = [l for l in r.stdout.splitlines() if 'first-choice flips' in l]
        res.setdefault(name, {})['check'] = (lines[-1] if lines else '(無輸出)') + ('' if r.returncode == 0 else '  [FAIL]')


def bench(a, res):
    cases = a.cases_file
    if not cases:
        cases = os.path.join(a.work, 'cases.bin')
        run([sys.executable, '-I', os.path.join(HERE, 'qsel_parity.py'), '--no-qsel', '--onnx', a.model,
             '--random', a.cases, '--dump', cases])
    exe = os.path.join(a.work, 'build', 'qsel_bench' + EXE)
    for name, _, _ in FORMATS:
        o = out_of([exe, '-t', '1', '-r', a.rounds, os.path.join(a.work, name + '.qsel'), cases])
        res.setdefault(name, {})['bench'] = [l.strip() for l in o.splitlines() if 'p50' in l or 'p95' in l or 'open' in l][:3]


def size(a, res):
    for name, _, _ in FORMATS:
        res.setdefault(name, {})['size'] = os.path.getsize(os.path.join(a.work, name + '.qsel'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True, help='model.onnx（旁邊要有 model.onnx.data）')
    ap.add_argument('--work', default=os.path.join(ROOT, 'build', 'formats'), help='輸出資料夾')
    ap.add_argument('--e4-pack', help='現成的 E4 權重包；不給就用 e4-calib 重跑')
    ap.add_argument('--steps', default='convert,build,check,bench,size')
    ap.add_argument('--cases', default='300', help='check／bench 的隨機請求數')
    ap.add_argument('--cases-file', help='bench 用的現成案例檔（qsel_bench cases.bin）')
    ap.add_argument('--rounds', default='3')
    ap.add_argument('--cc', default=os.environ.get('CC', 'cc'))
    a = ap.parse_args()
    a.model = os.path.abspath(a.model)
    a.work = os.path.abspath(a.work)
    os.makedirs(a.work, exist_ok=True)
    steps = a.steps.split(',')
    res = {}
    if 'convert' in steps:
        convert(a)
    if 'build' in steps:
        build(a)
    if 'check' in steps:
        check(a, res)
    if 'bench' in steps:
        bench(a, res)
    if 'size' in steps:
        size(a, res)
    print('\n== 彙總 ==')
    for name, _, desc in FORMATS:
        r = res.get(name, {})
        print(f'{name:3} {desc}')
        if 'size' in r:
            print(f'    大小 {r["size"]/1e6:.1f} MB')
        if 'check' in r:
            print(f'    比對 {r["check"]}')
        for l in r.get('bench', []):
            print(f'    量速 {l}')


if __name__ == '__main__':
    main()
