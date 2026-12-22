"""試し(2026-12-22、採用前): 熊谷の寒気の層(下から続く北風の層)が北西の風で厚い時刻を外す場合の比べ。北東の風(CAD)なら厚くても残す。
使い方(2_kanto_front/scripts から): PYTHONPATH=. python3 ../../archive/4_condition_tests/scripts/kanto_cold_layer_direction_test.py ../data"""
import sys
import numpy as np, pandas as pd
from kanto_profile_events import *
D = sys.argv[1]; f = flags(D); T = truth(D); P = pd.read_csv(D + '/profile_hourly.csv.gz', index_col=0, parse_dates=True); Z = np.arange(300, 3001, 300)
U, V = (P[[f'kum_{c}{z}' for z in Z]].values for c in 'uv'); dep = np.full(len(P), np.nan); cu = dep.copy(); cv = dep.copy()
for i in range(len(P)):
    ok = np.isfinite(V[i]); d = -1
    if ok.sum() < 4: continue
    for k in np.flatnonzero(ok):
        if V[i, k] >= 0: break
        d = k
    dep[i] = 0 if d < 0 else Z[d]
    if d >= 0: cu[i] = U[i, :d + 1][ok[:d + 1]].mean(); cv[i] = V[i, :d + 1][ok[:d + 1]].mean()
t = front_lines(D)[0]; L = f.index.isin(pd.to_datetime(t)); out = (f.index >= GAP[0]) & (f.index <= GAP[1]); m = missing(D); inn = lambda q: q[~((q.start >= GAP[0]) & (q.start <= GAP[1]))]; u = P.sfc_u.values
X = pd.read_csv(D + '/event_exclusions.csv', parse_dates=['start', 'end']).set_index('event'); GOOD = [22, 79, 85, 91, 108, 126, 133, 160]; BAD = [5, 30, 97]; SYN = [72, 172, 187, 193]; M = [127, 174]
E0 = ~(u <= -1); al = np.ones(len(P), bool)
print('条件 | 数 | 局地20 違う10 総観14 前線の日 でない日 CAD82 今の180 | 良い8 違う3 総観疑い4 微妙2')
for nm, c in [('今', al), ('東風', E0)] + [(f'{a}北西で{h}m以上を外す', (E0 if a else al) & ~((dep >= h) & (cu > 0))) for a in ('', '東風+') for h in (600, 900, 1200, 1500)] + [(f'東風+厚さ{h}m以上を外す(向き問わず)', E0 & ~(dep >= h)) for h in (900, 1200)] + [(f'{a}北西{w}m/s以上で{h}m以上を外す', (E0 if a else al) & ~((dep >= h) & (cu > 0) & (np.hypot(cu, cv) >= w))) for a in ('', '東風+') for h in (900, 1200) for w in (3, 4, 5)]:
    E = events(shape_ok(f).values & L & ~out & c, f.index, 6); E['miss'] = [m[a:b].mean() for a, b in zip(E.start, E.end)]; E = E[~(E.miss > MISS_MAX)]
    keep = lambda e: ((E.start <= X.end[e]) & (E.end >= X.start[e])).any(); r = {k: f'{hit(E, inn(v))}' for k, v in T.items()}
    print(nm, '|', len(E), '|', r['局地20'], r['違う10'], r['総観15'], r['日:前線'], r['日:違う'], r['CAD85'], r['今の180'], '|', *[sum(map(keep, g)) for g in (GOOD, BAD, SYN, M)], '落ちた良い', [e for e in GOOD if not keep(e)], '残った', [e for e in BAD + SYN if keep(e)])
    if 'm/s' in nm: print('    なくなる番号', [e for e in X.index if not keep(e)])
    v = T['局地20']; lost = [str(a)[:10] for a, b in zip(v.start, v.end) if not ((E.start <= b) & (E.end >= a)).any()]; print('    落ちた局地20', lost)

print('\n事例の中で「寒気の層が北西の風で厚い」時刻の割合で外す(東風の条件も加える)\n条件 | 数 | 局地20 違う10 総観14 前線の日 でない日 CAD82 今の180 | 良い8 違う3 総観疑い4 微妙2')
E = events(shape_ok(f).values & L & ~out & E0, f.index, 6); E['miss'] = [m[a:b].mean() for a, b in zip(E.start, E.end)]; EA = E[~(E.miss > MISS_MAX)]
for h in (600, 900, 1200):
    for w in (0, 3, 5):
        g = pd.Series(np.where(np.isfinite(dep), (dep >= h) & (cu > 0) & (np.hypot(cu, cv) >= w), np.nan), f.index)
        for sh in (.33, .5, .67):
            E = EA[[not g[a:b].mean() >= sh for a, b in zip(EA.start, EA.end)]]; keep = lambda e: ((E.start <= X.end[e]) & (E.end >= X.start[e])).any(); r = {k: hit(E, inn(v)) for k, v in T.items()}
            print(f'{h}m以上・{w}m/s以上・割合{sh}', '|', len(E), '|', r['局地20'], r['違う10'], r['総観15'], r['日:前線'], r['日:違う'], r['CAD85'], r['今の180'], '|', *[sum(map(keep, q)) for q in (GOOD, BAD, SYN, M)], '落ちた良い', [e for e in GOOD if not keep(e)], '残った', [e for e in BAD + SYN if keep(e)])
            if (h, w, sh) in ((900, 3, .5), (900, 5, .5)): print('    なくなる番号', [e for e in X.index if not keep(e)])

print('\n案: 1200 m 以上が半分以上なら外す')
for nm, q in (('北西だけ', (dep >= 1200) & (cu > 0)), ('向きを問わない', dep >= 1200)):
    g = pd.Series(np.where(np.isfinite(dep), q, np.nan), f.index); no = [g[a:b].mean() >= .5 for a, b in zip(EA.start, EA.end)]; E = EA[~np.array(no)]; keep = lambda e: ((E.start <= X.end[e]) & (E.end >= X.start[e])).any(); keepA = lambda e: ((EA.start <= X.end[e]) & (EA.end >= X.start[e])).any()
    w = [e for e in X.index if keepA(e) and not keep(e)]; print(nm, len(E), {k: hit(E, inn(v)) for k, v in T.items()}, '東風の条件のあとに外れる番号', w, 'うち CAD と重なる', [e for e in w if X.cad[e]], '良い8のうち外れる', [e for e in GOOD if e in w], '手で外した12のうち残る', [e for e in X.index[X.excluded.notna()] if keep(e)])
