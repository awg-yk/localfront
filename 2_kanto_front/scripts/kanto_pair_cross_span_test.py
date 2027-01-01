"""②の広がりを「不連続線をはさむ5 ℃以上の組(暖かい側だけに海からの風)」だけで測る案の試し。線はビューアにある時刻のもの(今の211・以前の条件の322・外した21事例の期間と前後)なので、そこにない時刻は数えていない。
使い方: python3 kanto_pair_cross_span_test.py <kanto_pair_chain_test.py の出力.pkl> <viewer> <data> <前の294事例の data>"""
import sys, json, pickle
import numpy as np, pandas as pd
import kanto_grid as K, kanto_strong_lines as SL, kanto_profile_runs as PR, kanto_profile_events as PE
from scipy.spatial import cKDTree
from kanto_profile_eval import events
PK, V, D, D0 = sys.argv[1:5]; d = pickle.load(open(PK, 'rb')); I, xy, A, B, ok, R, G = (d[k] for k in ('I', 'xy', 'A', 'B', 'ok', 'R', 'G')); M = (xy[A] + xy[B]) / 2; f = PR.flags(D); w = (f.sea_cho | f.sea_tat).values
ix = {t: i for i, t in enumerate(I)}; S = np.full(len(I), np.nan); n = np.zeros(len(I), int); has = np.zeros(len(I), bool)
for e in json.load(open(f'{V}/events.json'))['events']:
    if e['id'] > 1000: continue
    for fr in json.load(open(f"{V}/ev_{e['id']}.json"))['frames']:
        i = ix.get(pd.Timestamp(fr['t']))
        if i is None or not fr['lines']: continue
        has[i] = True; c = np.zeros(len(A), bool)
        for l in fr['lines']: q = (np.array(l['p']) - [140, 36]) * [K.KX, K.KY]; c |= SL.sides(xy, A, B, dict(xy=q, wn=np.c_[-np.diff(q[:, 1]), np.diff(q[:, 0])])) != 0
        k = np.flatnonzero(ok[i] & c); n[i] = len(k)
        if len(k): S[i] = np.hypot(*(M[k][:, None] - M[k][None]).transpose(2, 0, 1)).max()
rd = lambda p: pd.read_csv(f'{p}/event_exclusions.csv', parse_dates=['start', 'end']); X = rd(D); J = X[X.excluded.isna()]; X0 = rd(D0); J0 = X0[X0.excluded.isna()]; C = J0[J0.label.notna()]; BAD = X0[X0.excluded.isin(['総観規模の前線', '局地前線ではない'])]; TY = pd.read_csv(f'{D}/front_types.csv').set_index('event').type
ov = lambda a, b, E: bool(((E.start <= b) & (E.end >= a)).any()); syn = lambda a, b: (f.dep[a:b].dropna() >= PE.COLD_H).mean() >= PE.COLD_SHARE and f.turn[a:b].mean() <= -PE.TURN
print('線のある時刻', has.sum())
for m, q in (('線をはさむ組1本以上', n >= 1), ('線をはさむ組2本以上', n >= 2), ('線をはさむ組の広がり30 km', S >= 30), ('線をはさむ組の広がり50 km', S >= 50)):
    E = events(w & q, I, 6); y = np.array([syn(a, b) for a, b in zip(E.start, E.end)], bool); z = [ov(a, b, E) for a, b in zip(J.start, J.end)]
    print(f'{m}: 事例 {len(E)}(総観の形を除くと {(~y).sum()}) 今の211 {sum(z)} 前の294 {sum(ov(a, b, E) for a, b in zip(J0.start, J0.end))} 確認済み57 {sum(ov(a, b, E) for a, b in zip(C.start, C.end))} 総観・違うと判定20 {sum(ov(a, b, E) for a, b in zip(BAD.start, BAD.end))} 型 {TY.reindex(J.event[z]).value_counts().to_dict()}')
m = has & (np.nan_to_num(R['全部']) >= 50); print('今の②を満たす時刻', m.sum(), 'そのうち線をはさむ組だけでも50 km以上', (S[m] >= 50).mean().round(2), '線をはさむ組が1本もない', (n[m] == 0).mean().round(2))
m = has & (np.nan_to_num(R['境1']) >= 50); print('風の境目の案を満たす時刻', m.sum(), '線をはさむ5 ℃以上の組がつながりの中にある', np.mean([S[i] == S[i] for i in np.flatnonzero(m)]).round(2))
