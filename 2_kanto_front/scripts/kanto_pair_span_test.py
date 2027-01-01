"""②を「5 ℃以上の組どうしの一番遠い距離(組の中点の間)が S km 以上」にする案の試し(2027-01-01、ユーザーの案)。つながっていなくてもよい。組 = 隣どうし(ドロネー、40 km 以内)で 5 ℃以上、暖かい側だけに海からの風(風つき)。①と同時に6時間以上。
40 km 以内の組が1つの地点を共有するとき、中点の間は40 km 以下なので、50 km 以上なら必ず地点の重ならない2組がある。
使い方: python3 kanto_pair_span_test.py <hourly.pkl> <地点.csv> <kanto_pair_wind_select.py の出力.pkl> <data> [出力.pkl]"""
import sys, pickle
import numpy as np, pandas as pd
import kanto_grid as K, kanto_profile_runs as PR, kanto_profile_events as PE, kanto_strong_lines as SL
from kanto_profile_eval import events
from kanto_common import load_stations
HP, SPT, SEL, D = sys.argv[1:5]; P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = np.asarray(K.station_xy(S, N), float); ix = {n: i for i, n in enumerate(N)}; f = PR.flags(D); I = f.index; w = (f.sea_cho | f.sea_tat).values
T = np.array([P[n].temp[~P[n].index.duplicated()].reindex(I).values for n in N], float).T; del P; A, B = np.triu_indices(len(N), 1); k = SL.neighbours(xy); A, B = A[k], B[k]; MID = (xy[A] + xy[B]) / 2; DM = np.hypot(*(MID[:, None] - MID[None]).transpose(2, 0, 1)); v = np.nan_to_num((np.abs(T[:, A] - T[:, B]) / np.minimum(np.hypot(*(xy[A] - xy[B]).T), 10) * 10).round(3)) >= 5
far = lambda m: DM[np.ix_(m, m)].max() if len(m) else np.nan; all_ = np.array([far(np.flatnonzero(q)) if o and q.any() else np.nan for q, o in zip(v, w)]); pid = {frozenset((N[a], N[b])): i for i, (a, b) in enumerate(zip(A, B))}
_, L, PP, _ = pickle.load(open(SEL, 'rb')); L['span'] = [far([pid[frozenset(p)] for p in q]) for q in PP]; L['ind'] = [any(not set(a) & set(b) for i, a in enumerate(q) for b in q[:i]) for q in PP]; base = PE.detect(PE.satisfied(D, f)); X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); J = X[X.excluded.isna() & (X.event < 900)]; C = J[J.label.notna()]; M = X[X.excluded.notna()]
ov = lambda a, b, G: bool(((G.start <= b) & (G.end >= a)).any()); syn = lambda a, b: (f.dep[a:b].dropna() >= PE.COLD_H).mean() >= PE.COLD_SHARE and f.turn[a:b].mean() <= -PE.TURN; lost = {}
ws = (L.span.where(L.on)).reindex(I).values
for nm, q, ss in (('風つき', ws, (30, 40, 50, 60, 70, 100)), ('気温だけ', all_, (40, 50, 60, 100))):
    for s in ss:
        E = events(w & (np.nan_to_num(q, nan=-1) >= s), I, 6); new = np.array([not ov(a, b, base) for a, b in zip(E.start, E.end)]); y = np.array([syn(a, b) for a, b in zip(E.start, E.end)], bool); o = f'{nm} {s} km: 事例 {len(E)} 294 {sum(ov(a, b, E) for a, b in zip(J.start, J.end))} 確認57 {sum(ov(a, b, E) for a, b in zip(C.start, C.end))} 新しい {new.sum()}(総観の形でない {(new & ~y).sum()}) 前に外した {sum(ov(a, b, E) for a, b in zip(M.start, M.end))} 総観の形 {y.sum()}'
        if nm == '風つき': ln = np.array([L.len[a:b].notna().mean() for a, b in zip(E.start, E.end)]); l5 = np.array([(L.len[a:b] >= 50).mean() for a, b in zip(E.start, E.end)]); o += f' 線が半分以上 {(ln >= .5).sum()} 全部 {(ln == 1).sum()} 50 km以上の線が半分以上 {(l5 >= .5).sum()} 長さ中央 {np.nanmedian([L.len[a:b].median() for a, b in zip(E.start, E.end)]):.0f}'
        print(o); lost[nm, s] = [int(r.event) for r in C.itertuples() if not ov(r.start, r.end, E)]
        if (nm, s) == ('風つき', 50) and len(sys.argv) > 5: E.assign(new=new, syn=y, lh=ln).to_pickle(sys.argv[5])
print('50 km 以上で、地点の重ならない2組がない時刻', int((L.on & (L.span >= 50) & ~L.ind).sum())); print('外れる確認済み', lost['風つき', 50], ' 気温だけ', lost['気温だけ', 50]); m = np.concatenate([np.flatnonzero((I >= a) & (I <= b)) for a, b in zip(J.start, J.end)]); q = pd.Series(ws[m]); print('今の294の時刻の距離', q.quantile([.1, .25, .5, .75]).round(0).tolist(), '50 km 以上', (q >= 50).mean().round(2))
