import argparse
import os
import random
import sqlite3
import sys
import tempfile
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../..'))
import markov_stats as ms

def make_text(seed=7,size=120_000):
    rnd = random.Random(seed)
    syll = ['ма', 'ро', 'ка', 'ни', 'ту', 'ле', 'со', 'ва', 'ри', 'ён', 'жу', 'щи', 'ъ', 'ыб', 'эх']
    words = [''.join(rnd.choice(syll)) for _ in range(rnd.randint(1,4)) for _ in range(300)]
    junk = ['Hello', '123','«', '»', '—', '(', ')', ':', '\n', '\t', '  ', 'Ё', 'Привет', '...', '?!', 'ABC']
    out = []
    while sum(map(len,out)) < size:
        r = rnd.random()
        if r < 0.80:
            out.append(rnd.choice(words))
        elif r < 0.90:
            out.append(rnd.choice(words).capitalize())
        else:
            out.append(rnd.choice(junk))
        out.append(rnd.choice([' ', ' ', ' ', ', ', '. ', '! ', '? ', '']))
    return ''.join(out)


def brute_segments(text):
    segs,cur,prev = [],[],None
    for ch in text.lower():
        if ch in ms.ALPHABET:
            sym = ch
        elif ch in ms.WHITESPACE:
            sym = ' '
        else:
            sym = None
        if sym is None:
            if cur:
                segs.append(cur)
                cur = []
            prev = None
            continue
        cur.append(sym)
        prev = sym
    if cur:
        segs.append(cur)
    return [''.join(s) for s in segs]

def main():
    text = make_text()
    max_order = 13
    with tempfile.TemporaryDirectory() as d:
        corpus, db = os.path.join(d, 'c.txt'), os.path.join(d, 'm.sqlite')
        with open(corpus, 'w', encoding='utf-8') as f:
            f.write(text)
        ms.build(argparse.Namespace(corpus = corpus, db=db,max_order=max_order, min_count=1,unknown='break',limit_mb=None))

        expected = Counter()
        for seg in brute_segments(text):
            for i in range(len(seg)):
                for k in range(0, max_order + 1):
                    if i - k < 0:
                        break
                    expected[(k, seg[i - k:i], seg[i])] += 1
        totals = Counter()
        for (k,ctx,nxt),c, in expected.items():
            totals[(k,ctx)] +=c

        con = sqlite3.connect(db)
        rows = con.execute('SELECT k,ctx,nxt,cnt,prob FROM markov').fetchall()
        got ={(k,ctx,nxt):(c,p) for k,ctx,nxt,c,p in rows}
        assert len(got) == len(rows), "в базе есть дубликаты ключей"
        assert set(got) == set(expected), (
            f'наборы n-грамм различаются: в базе {len(got)}, ожидалось {len(expected)}')
        for key, (c, p) in got.items():
            assert c == expected[key], f'счётчик не совпал для {key}: {c} != {expected[key]}'
            want = expected[key] / totals[(key[0], key[1])]
            assert abs(p - want) < 1e-12, f'вероятность не совпала для {key}'
        for (k, ctx), t in totals.items():
            s = sum(p for (kk, cc, _), (_, p) in got.items() if kk == k and cc == ctx) if k <= 1 else None
            if s is not None:
                assert abs(s - 1) < 1e-9, f'сумма вероятностей для {(k, ctx)} = {s}'
        print(f'OK: {len(rows):,} строк, порядки 0..{max_order}, всё совпало с наивным подсчётом')

        db2 = os.path.join(d, 'm2.sqlite')
        ms.build(argparse.Namespace(corpus=corpus, db=db2, max_order=max_order,
                                    min_count=2, unknown='break', limit_mb=None))
        con2 = sqlite3.connect(db2)
        rows2 = {(k, c, n): (cnt, p) for k, c, n, cnt, p in con2.execute('SELECT k, ctx, nxt, cnt, prob FROM markov')}
        want2 = {key: v for key, v in got.items() if v[0] >= 2}
        assert set(rows2) == set(want2), 'min-count=2 отфильтровал не то'
        assert all(abs(rows2[key][1] - want2[key][1]) < 1e-12 for key in rows2), 'вероятности при min-count изменились'
        print(f'OK: min-count=2 -> {len(rows2):,} строк, вероятности те же')

    if __name__ == '__main__':
        main()


