import argparse
import datetime
import os
import random
import sqlite3
import sys
import time
from itertools import repeat


import numpy as np

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

ALPHABET =  ' !,.?' + 'абвгдежзийклмнопрстуфхцчшщъыьэюя' + 'ё'
assert list(ALPHABET) == sorted(ALPHABET) and len(ALPHABET) == 38
NSYM = len(ALPHABET)
SEP = NSYM
DROP = NSYM + 1
SPACE = 0
CODEPOINTS = np.array([ord(c) for c in ALPHABET], dtype=np.uint32)
WHITESPACE = '\t\n\r\x0b\x0c\xa0\u2002\u2003\u2009\u200a\u202f\u2028\u2029'
B = np.uint64(NSYM)

def make_lut(unknown):
    lut = np.full(0x110000, SEP if unknown == 'break' else DROP, dtype=np.uint8)
    for i,ch in enumerate(ALPHABET):
        lut[ord(ch)] = i
    for ch in WHITESPACE:
        lut[ord(ch)] = SPACE
    return lut

def load_codes(path, unknown = 'break', limit_mb = None):
    lut = make_lut(unknown)
    parts, prev, read = [], SEP, 0
    limit = int(limit_mb * 1048576) if limit_mb else None
    with open(path, 'r', encoding='utf8',errors='replace', newline='') as f:
        while True:
            s = f.read(1<<24)
            if not s:
                break
            read += len(s)
            cp = np.frombuffer(s.lower().encode('utf-32-le'), dtype=np.uint32)
            c = lut[cp]
            if unknown == 'drop':
                c = c[c != DROP]
            if c.size:
                before = np.empty_like(c)
                before[0] = prev
                before[1:] = c[:-1]
                c = c[~(((c == SPACE)|(c==SEP))&(c==before))]
                if c.size:
                    prev = int(c[-1])
                    parts.append(c)
            if limit and read >= limit:
                break
    parts.append(np.array([SEP], dtype=np.uint8))
    return np.concatenate(parts)

def compute_run(codes):
    n = len(codes)
    sep_pos = np.flatnonzero(codes == SEP)
    run = np.empty(n, dtype=np.uint8)
    step = 1<<32
    for st in range(0, n,step):
        ii = np.arange(st,min(n, st + step), dtype=np.int64)
        j = np.searchsorted(sep_pos, ii, side = 'left')
        run[st:st + len(ii)] = np.minimum(sep_pos[j] - ii,255)
    return run


INSERT_SQL = 'INSERT INTO markov(k,ctx,nxt,cnt,prob) VALUES (?,?,?,?,?)'

def to_strings(matrix):
    cp = np.ascontiguousarray(CODEPOINTS[matrix])
    return cp.view(f'U{cp.shape[1]}')[:,0].tolist()

def insert_rows(con,k,ctx_m,nxt,cnt,prob):
    ctx_list = to_strings(ctx_m) if k>0 else [''] * len(nxt)
    nxt_list = to_strings(nxt.reshape(-1,1))
    con.executemany(INSERT_SQL, zip(repeat(k), ctx_list, nxt_list,cnt.tolist(),prob.tolist()))


def build(args):
    t_start = time.time()
    if os.path.exists(args.db):
        os.remove(args.db)
    os.makedirs(os.path.dirname(os.path.abspath(args.db)), exist_ok = True)

    print(f"Читаю и нормализую корпус:{args.corpus}")
    codes = load_codes(args.corpus, args.unknown,args.limit_mb)
    n = len(codes)
    symbols = int((codes < NSYM).sum())
    print(f'  допустимых символов: {symbols:,}; разрывов: {n-symbols:,}')
    run = compute_run(codes)

    con = sqlite3.connect(args.db)
    con.executescript('''
            PRAGMA page_size = 16384;
            PRAGMA journal_mode = OFF;
            PRAGMA synchronous = OFF;
            PRAGMA locking_mode = EXCLUSIVE;
            PRAGMA cache_size = -800000;
            CREATE TABLE markov (
                k INTEGER NOT NULL,
                ctx TEXT NOT NULL,
                nxt TEXT NOT NULL,
                cnt INTEGER NOT NULL,
                prob REAL NOT NULL,
                PRIMARY KEY (k,ctx,nxt)
            ) WITHOUT ROWID;
            CREATE TABLE stats (k INTEGER PRIMARY KEY, occurrence INTEGER, contexts INTEGER, rows_stored INTEGER);
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
            ''')
    K = args.max_order
    stats = {}
    def finish_order(k,occ,ctxs,rows):
        stats[k] = (occ, ctxs, rows)
        con.execute('INSERT INTO stats VALUES (?,?,?,?)', (k,occ,ctxs,rows))
        con.commit()
        print(f' k={k:>2}: вхождений {occ:>12,} контекстов {ctxs:>11,} строк в базе {rows:>11,} '
              f'({time.time() - t_start:.0f} c)')

    print('Считаю вероятности')
    c1 = np.bincount(codes[codes < NSYM], minlength=NSYM).astype(np.int64)
    nz = np.flatnonzero(c1)
    insert_rows(con,0,None, nz.astype(np.uint8), c1[nz], c1[nz]/c1.sum())
    finish_order(0,int(c1.sum()), 1, len(nz))
    if K >= 1:
        pair = np.zeros(n,dtype=np.uint16)
        pair[:-1] = codes[:-1].astype(np.uint16) *39 +codes[1:]
        sel = pair[run >=2]
        c2 = np.bincount(sel, minlength=39 * 39).astype(np.int64).reshape(39,39)[:NSYM, :NSYM]
        tot = c2.sum(axis=1)
        a_idx,b_idx = np.nonzero(c2)
        cnt = c2[a_idx,b_idx]
        prob = cnt / tot[a_idx]
        keep = cnt >= args.min_count
        insert_rows(con,1,a_idx[keep].astype(np.int8).reshape(-1,1),b_idx[keep].astype(np.int8).reshape(-1,1),
                    cnt[keep],prob[keep])
        finish_order(1,int(c2.sum()), int((tot > 0).sum()), int(keep.sum()))
        del sel

    if K >= 2:
        pos3 = np.flatnonzero(run >= 3).astype(np.int32)
        order = pos3[np.argsort(pair[pos3], kind = "stable")]
        del pos3
        starts = np.searchsorted(pair[order], np.arange(39*39 +2), side="left")
        for k in range(2, K+1):
            m = k+1
            occ = ctxs = rows = 0
            for a in range(NSYM):
                for b in range(NSYM):
                    p = a* 39 + b
                    s,e = starts[p], starts[p+1]
                    if s == e:
                        continue
                    pos = order[s:e]
                    pos = pos[run[pos]>=m]
                    if pos.size == 0:
                        continue
                    key = codes[pos + 2].astype(np.uint64)
                    for j in range(3,m):
                        key  = key * B + codes[pos+j].astype(np.uint64)
                    key.sort()
                    flag = np.empty(key.size, dtype = bool)
                    flag[0]=True
                    np.not_equal(key[1:],key[:-1],out=flag[1:])
                    idx = np.flatnonzero(flag)
                    uk = key[idx]
                    cnt = np.diff(np.append(idx, key.size))
                    ctxkey = uk // B
                    gflag =np.empty(uk.size, dtype = bool)
                    gflag[0]=True
                    np.not_equal(ctxkey[1:],ctxkey[:-1],out=gflag[1:])
                    gstart = np.flatnonzero(gflag)
                    totals = np.add.reduceat(cnt, gstart)
                    glen = np.diff(np.append(gstart, uk.size))
                    prob = cnt / np.repeat(totals, glen)
                    occ +=int(cnt.sum())
                    ctxs +=len(gstart)
                    keep = cnt >= args.min_count
                    if not keep.any():
                        continue
                    tmp = uk[keep]
                    cnt,prob = cnt[keep], prob[keep]
                    mat = np.empty((tmp.size,m), dtype=np.int8)
                    mat[:,0],mat[:,1] = a, b
                    for col in range(m-1,1,-1):
                        mat[:,col] = (tmp % B).astype(np.uint8)
                        tmp = tmp // B
                    insert_rows(con,k,mat[:,:m-1],mat[:,m-1],cnt,prob)
                    rows += int(cnt.size)
            finish_order(k,occ,ctxs,rows)

    meta = {
        'created': datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
        'corpus': os.path.abspath(args.corpus),
        'alphabet': ALPHABET,
        'max_order': K,
        'min_count': args.min_count,
        'unknown_symbols': args.unknown,
        'symbols_in_corpus': symbols,
    }
    con.executemany('INSERT INTO meta VALUES (?,?)', [(k,str(v)) for k, v in meta.items()])
    con.commit()
    con.close()
    db_size = os.path.getsize(args.db)
    print(f'\nГотово за {time.time()-t_start:.0f} c. База: {os.path.abspath(args.db)}'
          f'({db_size / 1048576:.1f}MiB')


def norm_ctx(text):
    text= text.lower()
    bad = sorted({c for c in text if c not in ALPHABET})
    if bad:
        sys.exit(f'Символы вне алфавита: {bad}. Допустимы "{ALPHABET}"')
    return text

def cmd_stats(args):
    con = sqlite3.connect(args.db)
    print('Метаданные:')
    for k,v in con.execute('SELECT key, value FROM meta'):
        print(f" {k:<18}{v}")
    print(f'\n{"k":>3}{"вхождений":>16}{"контекстов":>14}{"строк в базе":>16}')
    for k,occ, ctxs,rows, in con.execute('SELECT * FROM stats ORDER BY k'):
        print(f"{k:>3}{occ:>16}{ctxs:>14}{rows:>16}")
    print(f"\nРазмер файла: {os.path.getsize(args.db)/1048576:.1f}MiB")


def cmd_query(args):
    ctx = norm_ctx(args.ctx) if args.ctx else ''
    con = sqlite3.connect(args.db)
    rows = con.execute('SELECT nxt, cnt, prob FROM markov WHERE k=? AND ctx=? ORDER BY cnt DESC LIMIT ?',
                       (len(ctx), ctx, args.top)).fetchall()
    print(f"Контекст '{ctx}' (k={len(ctx)}): что идет дальше")
    if not rows:
        print(' такого контекста в базе нет')
    for nxt,cnt,prob in rows:
        shown = {' ': '<пробел>'}.get(nxt,nxt)
        print(f' {shown:<9}{cnt:>12,} p = {prob:.6f}')


def cmd_generate(args):
    rng = random.Random(args.seed)
    con = sqlite3.connect(args.db)
    text = norm_ctx(args.prefix) if args.prefix else ''
    for _ in range(args.length):
        for k in range(min(args.order,len(text)),-1,-1):
            ctx = text[len(text) - k:] if k else ''
            rows = con.execute('SELECT nxt,cnt FROM markov WHERE k=? AND ctx=?', (k, ctx)).fetchall()
            if rows:
                break
        chars,weights = zip(*rows)
        text += rng.choices(chars, weights)[0]
    print(text)

def main():
    ap = argparse.ArgumentParser(description='Статистика языка: вероятности символов после k предыдущих')
    sub = ap.add_subparsers(dest='cmd', required=True)

    b = sub.add_parser('build', help='построить базу по корпусу')
    b.add_argument('corpus', help='текстовый файл корпуса (результат задания 1)')
    b.add_argument('--db', default=os.path.join('data', 'markov.sqlite'))
    b.add_argument('--max-order', type=int, default=13, help='максимальная длина контекста (по заданию 13)')
    b.add_argument('--min-count', type=int, default=1,
                   help='хранить только n-граммы, встретившиеся не реже N раз (1 = всё; 2 заметно уменьшает базу). '
                        'Вероятности при этом считаются по полным данным')
    b.add_argument('--unknown', choices=('break', 'drop'), default='break',
                   help='что делать с символами вне алфавита: break - разрыв контекста, drop - выбросить')
    b.add_argument('--limit-mb', type=float, default=None, help='взять только начало корпуса (для проверки)')
    b.set_defaults(fn=build)

    s = sub.add_parser('stats', help='сводка по базе')
    s.add_argument('--db', default=os.path.join('data', 'markov.sqlite'))
    s.set_defaults(fn=cmd_stats)

    q = sub.add_parser('query', help='вероятности продолжений для контекста')
    q.add_argument('--db', default=os.path.join('data', 'markov.sqlite'))
    q.add_argument('--ctx', default='', help='контекст (пусто = буквы "в целом")')
    q.add_argument('--top', type=int, default=15)
    q.set_defaults(fn=cmd_query)

    g = sub.add_parser('generate', help='демонстрация: генерация текста по цепи Маркова')
    g.add_argument('--db', default=os.path.join('data', 'markov.sqlite'))
    g.add_argument('--order', type=int, default=6)
    g.add_argument('--length', type=int, default=300)
    g.add_argument('--prefix', default='')
    g.add_argument('--seed', type=int, default=None)
    g.set_defaults(fn=cmd_generate)

    args = ap.parse_args()
    args.fn(args)


if __name__ == '__main__':
    main()



















