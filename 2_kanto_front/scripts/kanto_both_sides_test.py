"""②の組の、暖かい側・冷たい側の地点の数の条件の比べ(2027-01-01、ユーザーの「冷たい側が2地点以上も入れないのか」)。毎時の組は kanto_pair_wind_select.py の出力を使う。①②が同時に6時間以上。
使い方: python3 kanto_both_sides_test.py <kanto_pair_wind_select.py の出力.pkl> <data>"""
import sys, pickle, collections
import numpy as np, pandas as pd
import kanto_profile_runs as PR, kanto_profile_events as PE
from kanto_profile_eval import events
_, L, PP, Z = pickle.load(open(sys.argv[1], 'rb')); D = sys.argv[2]; f = PR.flags(D); I = f.index; base = PE.detect(PE.satisfied(D, f)); X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); J = X[X.excluded.isna() & (X.event < 900)]; C = J[J.label.notna()]; M = X[X.excluded.notna()]
L['w'] = [len({p[0] for p in q}) for q in PP]; L['c'] = [len({p[1] for p in q}) for q in PP]; L['ind'] = [any(not set(a) & set(b) for i, a in enumerate(q) for b in q[:i]) for q in PP]; ov = lambda a, b, G: bool(((G.start <= b) & (G.end >= a)).any()); syn = lambda a, b: (f.dep[a:b].dropna() >= PE.COLD_H).mean() >= PE.COLD_SHARE and f.turn[a:b].mean() <= -PE.TURN; R = {}
for n, m in (('1本以上', L.nw >= 1), ('2本以上', L.nw >= 2), ('暖2', L.w >= 2), ('冷2', L.c >= 2), ('両側とも2', (L.w >= 2) & (L.c >= 2)), ('地点の重ならない組が2本', L.ind), ('両側とも3', (L.w >= 3) & (L.c >= 3))):
    E = events((L.on & m).reindex(I, fill_value=False).values, I, 6); R[n] = E; new = np.array([not ov(a, b, base) for a, b in zip(E.start, E.end)]); s = np.array([syn(a, b) for a, b in zip(E.start, E.end)]); ln = np.array([L.len[a:b].notna().mean() for a, b in zip(E.start, E.end)]); le = [L.len[a:b].median() for a, b in zip(E.start, E.end)]
    print(f'{n}: 事例 {len(E)} 294 {sum(ov(a, b, E) for a, b in zip(J.start, J.end))} 確認57 {sum(ov(a, b, E) for a, b in zip(C.start, C.end))} 新しい {new.sum()}(総観の形でない {(new & ~s).sum()}) 前に外した {sum(ov(a, b, E) for a, b in zip(M.start, M.end))} 線が半分以上 {(ln >= .5).sum()} 全部 {(ln == 1).sum()} 長さ中央 {np.nanmedian(le):.0f}')
a, b = R['暖2'], R['両側とも2']; o = a[[not ov(x, y, b) for x, y in zip(a.start, a.end)]]; print('暖2にあって両側2にない', len(o)); q = [PP[i] for x, y in zip(o.start, o.end) for i in np.flatnonzero((L.index >= x) & (L.index <= y) & (L.c == 1).values & (L.w >= 2).values)]; print(' 冷たい側1地点の時刻の、その地点', collections.Counter(z[0][1] for z in q).most_common(6))
q = [z for z, k in zip(PP, (L.on & (L.w == 1) & (L.c >= 1)).values) if k]; print('暖かい側1地点の時刻', len(q), collections.Counter(z[0][0] for z in q).most_common(6)); q = [z for z, k in zip(PP, (L.on & (L.c == 1)).values) if k]; print('冷たい側1地点の時刻', len(q), collections.Counter(z[0][1] for z in q).most_common(6))
print('外れる確認済み', {n: [int(r.event) for r in C.itertuples() if not ov(r.start, r.end, R[n])] for n in ('暖2', '冷2', '両側とも2')}); r = pd.DataFrame({n: [ov(a, b, E) for a, b in zip(o.start, o.end)] for n, E in R.items() if 0})
