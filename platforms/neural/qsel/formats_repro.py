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
  engine   引擎層比對：把五個檔各包成套件（model.qsel＋manifest.json＋vocab.json，後兩個取自 model.onnx 旁），建 0c-neural 與
           decode 驅動（用 -DQSEL_TEST_HOOKS 編：逐題 TSV 只在這個建置寫）（Linux／macOS：make；Windows：build_windows.cmd、build_native_windows.cmd），用 --requests 給的請求檔
           （rerank 請求，一行一個 JSON）逐題算融合決策，對 f32 數「首選、第二名、提示」變動的題數，輸出 N 題中 X 題。
           B、D 各跑精確路徑與開認證（Bcert、Dcert）兩種。不經解碼器，所以沒有 keepHabit。需要 --data（字典資料夾）。
最後印一張彙總表。只用隨機合法請求與 repo 內的公開資料，不含真人輸入。
需要：go、cc、python3、make（engine 步驟在 Windows 改用 MSVC）；check／bench／重跑 E4 另需 numpy（bench 與重跑 E4 另需 onnxruntime、onnx）。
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


def out_of(cmd, ok=(0,), **kw):
    print('>', ' '.join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kw)
    print(r.stdout, end='')
    if r.returncode not in ok:
        raise subprocess.CalledProcessError(r.returncode, cmd, r.stdout)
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
               '--test', os.path.join(a.work, name + '.qsel'), '--cases', a.cases,
               # qsel_reference（float64 參考）只讀 f32／f16 檔；低秩與 E4B11 檔不做這項
               '--ref-cases', '20' if name == 'A' else '0']
        r = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print(f'--- {name}\n{r.stdout}')
        lines = [l for l in r.stdout.splitlines() if 'first-choice flips' in l]
        res.setdefault(name, {})['check'] = (lines[-1] if lines else '(無輸出)') + ('' if r.returncode == 0 else '  [FAIL]')


def machine_info(a, cases):
    """機器與資料檔所在碟（量速結果要連同這些一起看）。"""
    import hashlib
    print('== 機器 ==')
    print('OS:', platform.platform(), '| CPU:', platform.processor() or platform.machine())
    try:
        if os.name == 'nt':
            cpu = subprocess.run(['powershell', '-NoProfile', '-Command', '(Get-CimInstance Win32_Processor).Name'], capture_output=True, text=True).stdout.strip()
            disk = subprocess.run(['powershell', '-NoProfile', '-Command',
                                   "$p=(Get-Partition -DriveLetter '%s' -ErrorAction SilentlyContinue); "
                                   "if($p){Get-PhysicalDisk -DeviceNumber $p.DiskNumber | Format-List FriendlyName,MediaType,BusType}" % os.path.splitdrive(a.work)[0][:1]],
                                  capture_output=True, text=True).stdout.strip()
        elif sys.platform == 'darwin':
            cpu = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True).stdout.strip()
            disk = subprocess.run(['diskutil', 'info', a.work], capture_output=True, text=True).stdout.strip()
        else:
            cpu = next((l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')), '')
            disk = subprocess.run(['lsblk', '-d', '-o', 'NAME,MODEL,ROTA'], capture_output=True, text=True).stdout.strip()
        print('CPU model:', cpu)
        print('disk of --work:', disk)
    except Exception as e:  # 只是附註，取不到不擋量測
        print('(機器資訊取得失敗:', e, ')')
    print('cases file:', cases, 'sha256', hashlib.sha256(open(cases, 'rb').read()).hexdigest()[:16])
    print('建議：關掉背景程式；多輪（--rounds）取中位數。這裡量的是精確路徑（qsel_score_packed），不含認證路徑與冷列分組，那要引擎層的計數檔（見 README）。')


def percentile(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(len(v) * q))]


def bench(a, res):
    cases = a.cases_file
    if not cases:
        cases = os.path.join(a.work, 'cases.bin')
        run([sys.executable, '-I', os.path.join(HERE, 'qsel_parity.py'), '--no-qsel', '--onnx', a.model,
             '--random', a.cases, '--dump', cases])
    machine_info(a, cases)
    exe = os.path.join(a.work, 'build', 'qsel_bench' + EXE)
    csvdir = os.path.join(a.work, 'bench')
    os.makedirs(csvdir, exist_ok=True)
    lat = {name: [] for name, _, _ in FORMATS}
    # 格式交錯：每一輪 f32、A、B、C、D 輪流各跑一遍，不是一種跑完再換下一種
    for rnd in range(int(a.rounds)):
        for name, _, _ in FORMATS:
            f = os.path.join(csvdir, f'{name}-r{rnd}.csv')
            out_of([exe, '-t', '1', '-r', '1', '-c', f, os.path.join(a.work, name + '.qsel'), cases], ok=(0, 1))  # 1＝與 onnxruntime 分數差超界（f16／E4 檔本來就會），延遲照記
            lat[name] += [float(l.split(',')[2]) for l in open(f).read().splitlines()[1:]]
    print(f'逐題延遲 CSV：{csvdir}（case,round,ms；檔名＝格式-輪）')
    for name, _, _ in FORMATS:
        v = lat[name]
        res.setdefault(name, {})['bench'] = [f'p50 {percentile(v, .5):.2f} ms  p95 {percentile(v, .95):.2f} ms  (n={len(v)})']


def pkgs(a):
    srcdir = a.pair_dir or os.path.dirname(a.model)
    out = {}
    for name, _, _ in FORMATS:
        d = os.path.join(a.work, 'pkg', name)
        os.makedirs(d, exist_ok=True)
        shutil.copyfile(os.path.join(a.work, name + '.qsel'), os.path.join(d, 'model.qsel'))
        for f in ('manifest.json', 'vocab.json'):
            shutil.copyfile(os.path.join(srcdir, f), os.path.join(d, f))
        out[name] = d
    return out


def build_engine(a):
    """回傳 (worker, decode)。"""
    b = os.path.join(a.work, 'build')
    nat = os.path.join(a.work, 'native')
    if os.name == 'nt':
        run(['cmd', '/c', os.path.join(HERE, 'build_windows.cmd'), b])
        # certreq 寫逐題 TSV 的程式只在 -DQSEL_TEST_HOOKS 建置裡；預設建置不寫
        run(['cmd', '/c', os.path.join(ROOT, 'scripts', 'build_native_windows.cmd'), nat, '', 'drivers'],
            env=dict(os.environ, CL='/DQSEL_TEST_HOOKS'))
        return os.path.join(b, '0c-neural.exe'), os.path.join(nat, 'decode.exe')
    import hashlib
    h = hashlib.sha256()
    for f in ('worker.c', 'qsel.c', 'qsel.h', 'qsel_f16.h', 'qsel_e4.h', 'qsel_variant.h', 'qsel_dispatch.c', 'qsel_win.h',
              'qsel_lowrank.c', 'qsel_lowrank.h', 'qsel_disk.c', 'qsel_disk.h'):
        h.update(open(os.path.join(HERE, f), 'rb').read())
    objs = [os.path.join(b, o) for o in sorted(os.listdir(b)) if o.endswith('.o')]
    cflags = os.environ.get('CFLAGS', '-O3').split() + ['-std=c11', '-Wall', '-Wextra']
    worker = os.path.join(b, '0c-neural')
    run([a.cc] + cflags + ['-DQSEL_SOURCE_SHA="%s"' % h.hexdigest(), '-o', worker, os.path.join(HERE, 'worker.c')] + objs + ['-lm', '-lpthread'])
    run(['make', '-C', ROOT, 'NATIVE_OUT=' + nat, 'CPPFLAGS=-DQSEL_TEST_HOOKS', os.path.join(nat, 'decode')])
    return worker, os.path.join(nat, 'decode')


def engine(a, res):
    if not a.requests:
        sys.exit('engine 步驟要 --requests 名稱=請求檔（可重複）')
    if not a.data:
        sys.exit('engine 步驟要 --data（字典資料夾，含 manifest.json）')
    pk = pkgs(a)
    worker, decode = build_engine(a)
    runs = [(n, n, False) for n, _, _ in FORMATS] + [('Bcert', 'B', True), ('Dcert', 'D', True)]
    table = {}
    for setname, req in a.requests:
        dumps = {}
        for label, fmt, bounds in runs:
            f = os.path.join(a.work, 'engine', setname, label + '.tsv')
            os.makedirs(os.path.dirname(f), exist_ok=True)
            env = dict(os.environ, ZUIN_TEST_NEURAL_WORKER=worker, ZC_TEST_THREADS='4', ZUIN_TEST_DEADLINE_MS='60000',
                       ZUIN_TEST_CERTREQ_DUMP=f)
            env.pop('ZUIN_TEST_NO_BOUNDS', None)
            if not bounds:
                env['ZUIN_TEST_NO_BOUNDS'] = '1'  # 只要有設這個變數就關認證（值不看），所以開認證時不能設
            stdin = ('rankpack\t%s\t\ncertreq\t%s\t\n' % (pk[fmt], req)).encode()
            r = subprocess.run([decode, '--data', a.data], input=stdin, capture_output=True, env=env)
            line = [l for l in r.stdout.decode('utf-8', 'replace').splitlines() if l.startswith('certreq')]
            print(setname, label, r.returncode, line, flush=True)
            if r.returncode:
                sys.exit('decode 失敗：%s %s' % (setname, label))
            dumps[label] = [l.rstrip('\n').split('\t') for l in open(f, encoding='utf-8')]
        base = dumps['f32']
        for label, _, _ in runs[1:]:
            cur = dumps[label]
            n = min(len(base), len(cur))
            cnt = [sum(base[i][c] != cur[i][c] for i in range(n)) for c in (1, 2, 3)]
            anyc = sum(base[i][1:4] != cur[i][1:4] for i in range(n))
            table[(setname, label)] = (n, cnt, anyc)
    print('\n== 引擎層比對（對 f32；N 題中 X 題；無 keepHabit）==')
    for (setname, label), (n, cnt, anyc) in table.items():
        print(f'{setname} {label}: 首選 {n} 題中 {cnt[0]} 題；第二名 {cnt[1]} 題；提示 {cnt[2]} 題；三者任一 {anyc} 題')
    res['engine'] = table


def size(a, res):
    for name, _, _ in FORMATS:
        res.setdefault(name, {})['size'] = os.path.getsize(os.path.join(a.work, name + '.qsel'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True, help='model.onnx（旁邊要有 model.onnx.data）')
    ap.add_argument('--work', default=os.path.join(ROOT, 'build', 'formats'), help='輸出資料夾')
    ap.add_argument('--e4-pack', help='現成的 E4 權重包；不給就用 e4-calib 重跑')
    ap.add_argument('--steps', default='convert,build,check,bench,size')  # engine 要另外選
    ap.add_argument('--cases', default='300', help='check／bench 的隨機請求數')
    ap.add_argument('--cases-file', help='bench 用的現成案例檔（qsel_bench cases.bin）')
    ap.add_argument('--rounds', default='3')
    ap.add_argument('--pair-dir', help='engine 步驟：放 manifest.json、vocab.json 的資料夾（要與 --data 的字典配對，例如 models/upstream/select）；預設在 model.onnx 旁')
    ap.add_argument('--data', help='engine 步驟：字典資料夾（含 manifest.json）')
    ap.add_argument('--requests', action='append', default=[], metavar='名稱=請求檔', help='engine 步驟：rerank 請求檔，可重複')
    ap.add_argument('--cc', default=os.environ.get('CC', 'cc'))
    a = ap.parse_args()
    a.requests = [(x.split('=', 1)[0], os.path.abspath(x.split('=', 1)[1])) for x in a.requests]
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
    if 'engine' in steps:
        engine(a, res)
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
