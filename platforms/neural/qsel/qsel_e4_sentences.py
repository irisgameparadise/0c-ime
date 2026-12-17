#!/usr/bin/env python3
"""E4B11 校準用的句子清單：由原作 testdata/cases 的公開讀音，固定種子組成（e4-calib/items-calib.txt）。

  python3 -I qsel_e4_sentences.py --cases ../../../testdata/cases --out items-calib.txt

讀音來源：context_cases.tsv、first_choice_cases.tsv 的 reading 欄與 passive_sequences.json 每一步的 reading；
不用 field_cases.tsv（那是使用者回報的案例）。句子＝1～3 個讀音接起來（≤ 24 音節），random.Random(202)；
先排除 random.Random(1) 的 150 句（評測用的舊句）與 random.Random(101) 的前 1,300 句（測試句），取前 220 句不重複的。
"""
import argparse
import csv
import json
import random
import re
from pathlib import Path


def readings(cases):
    out = []

    def add(r):
        r = ' '.join((r or '').split())
        if r and re.fullmatch(r'[ㄅ-ㄩ˙ˊˇˋ ]+', r) and r not in out:
            out.append(r)
    for fn in ('context_cases.tsv', 'first_choice_cases.tsv'):
        for row in csv.DictReader(open(cases / fn, encoding='utf-8'), delimiter='\t'):
            add(row.get('reading'))
    for x in json.load(open(cases / 'passive_sequences.json', encoding='utf-8')):
        for st in x['steps']:
            add(st.get('reading'))
    return out


def build_items(base, n, seed):
    rnd, items = random.Random(seed), []
    while len(items) < n:
        parts = [rnd.choice(base) for _ in range(rnd.choice((1, 2, 2, 3)))]
        r = ' '.join(parts)
        if len(r.split()) <= 24:
            items.append(r)
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cases', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    base = readings(Path(args.cases))
    old = set(build_items(base, 150, 1))
    test = [x for x in dict.fromkeys(build_items(base, 1500, 101)) if x not in old][:1300]
    ts = set(test)
    calib = [x for x in dict.fromkeys(build_items(base, 1000, 202)) if x not in old and x not in ts][:220]
    open(args.out, 'w', encoding='utf-8', newline='\n').write('\n'.join(calib) + '\n')
    print(len(base), 'readings,', len(calib), 'sentences')


if __name__ == '__main__':
    main()
