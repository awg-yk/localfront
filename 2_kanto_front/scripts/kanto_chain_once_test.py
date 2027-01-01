"""ユーザーの案(2027-01-01)の試し: ② = 5 ℃以上の組がつながった線(同じ地点を使う組どうしをつなぐ)の長さが50 km以上。6時間の条件は①(海からの風)だけにかけ、②は①の期間の中で n 時間以上あればよい。
長さの測り方: 中点 = つながりの中で一番遠い2組の真ん中どうし / 端 = 一番遠い2地点。組 = 風つき(暖かい側だけに海からの風)/ 気温だけ
期間: 1つの①の期間に②の時刻が離れて入ることがあるので、②の最初から最後までの長さも出す
使い方: python3 kanto_chain_once_test.py <kanto_pair_chain_test.py の出力.pkl> <data> <前の294事例の data> <viewer> <出力.pkl>"""
import sys, pickle, json
import numpy as np, pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_profile_runs as PR, kanto_profile_events as PE
from kanto_profile_eval import events
PK, D, D0, V, OUT = sys.argv[1:6]; d = pickle.load(open(PK, 'rb')); I, xy, A, B = (d[k] for k in ('I', 'xy', 'A', 'B')); f = PR.flags(D); w = (f.sea_cho | f.sea_tat).values; M = (xy[A] + xy[B]) / 2
pd_ = lambda P: np.hypot(*(P[:, None] - P[None]).transpose(2, 0, 1)); DM, DP = pd_(M), pd_(xy); JS = (A[:, None] == A) | (A[:, None] == B) | (B[:, None] == A) | (B[:, None] == B)
R, G = {}, {}
for nm, ok in (('風つき', d['ok']), ('気温だけ', d['v'])):
    for m in ('中点', '端'): R[nm, m] = np.full(len(I), np.nan)
    for i in np.flatnonzero(w & ok.any(1)):
        k = np.flatnonzero(ok[i]); l = connected_components(coo_matrix(JS[np.ix_(k, k)]), directed=False)[1]; best = [-1, -1]
        for u in range(l.max() + 1):
            q = k[l == u]; s = np.unique(np.r_[A[q], B[q]])
            for j, x in enumerate((DM[np.ix_(q, q)].max(), DP[np.ix_(s, s)].max())):
                if x > best[j]: best[j] = x; G[nm, ('中点', '端')[j], i] = q
        R[nm, '中点'][i], R[nm, '端'][i] = best
rd = lambda p: pd.read_csv(f'{p}/event_exclusions.csv', parse_dates=['start', 'end']); X = rd(D); J = X[X.excluded.isna()]; X0 = rd(D0); J0 = X0[X0.excluded.isna()]; C = J0[J0.label.notna()]; BAD = X0[X0.excluded.isin(['総観規模の前線', '局地前線ではない'])]; TY0 = J0.copy()
syn = lambda a, b: (f.dep[a:b].dropna() >= PE.COLD_H).mean() >= PE.COLD_SHARE and f.turn[a:b].mean() <= -PE.TURN; W = events(w, I, 6); W['h'] = (W.end - W.start).dt.total_seconds() / 3600 + 1; print('①だけで6時間以上の期間', len(W), '長さ', W.h.quantile([.25, .5, .75, .95, 1]).tolist())
LN = {}
for e in json.load(open(f'{V}/events.json'))['events']:
    if e['id'] < 1000:
        for fr in json.load(open(f"{V}/ev_{e['id']}.json"))['frames']:
            if fr['lines']: LN[pd.Timestamp(fr['t'])] = cKDTree(np.concatenate([(np.array(l['p']) - [140, 36]) * [K.KX, K.KY] for l in fr['lines']]))
p = [np.flatnonzero((I >= a) & (I <= b)) for a, b in zip(W.start, W.end)]; res = {}
for (nm, m), q in R.items():
    on = np.nan_to_num(q, nan=-1) >= 50
    for n in (1, 2, 3, 6):
        s = [(I[k[on[k]][0]], I[k[on[k]][-1]], on[k].sum(), len(k)) for k in p if on[k].sum() >= n]; E = pd.DataFrame(s, columns=['start', 'end', 'n', 'wind']); E['syn'] = [bool(syn(a, b)) for a, b in zip(E.start, E.end)]; res[nm, m, n] = E
        ov = lambda r: bool(((E.start <= r.end) & (E.end >= r.start)).any()); z = lambda Y: sum(ov(r) for r in Y.itertuples()); sp = (E.end - E.start).dt.total_seconds() / 3600 + 1
        g = [i for i in np.flatnonzero(on & w) if I[i] in LN]; dd = np.array([LN[I[i]].query(M[G[nm, m, i]])[0].max() for i in g]); near = (dd <= 20).mean(); cov = np.mean([I[i] in LN for i in np.flatnonzero(on & w)])
        print(f'{nm} {m} ②{n}時間以上: {len(E)}(総観の形を除くと {(~E.syn).sum()}) 今の211 {z(J)} 前の294 {z(J0)} 確認済み57 {z(C)} 総観・違う20 {z(BAD)} | ②の最初〜最後 中央値 {sp.median():.0f} 90% {sp.quantile(.9):.0f} 最長 {sp.max():.0f} h' + (f' | 全部の組が線から20 km以内 {near:.0%}(線のある時刻 {cov:.0%})' if n == 1 else ''), flush=True)
pickle.dump(dict(R=R, G=G, res=res, W=W), open(OUT, 'wb'))
# ②の時刻に、つながりの組が不連続線をはさむかを事例ごとに数える(線がビューアにある時刻だけ)
import kanto_strong_lines as SL
X2 = {nm: np.full(len(I), np.nan) for nm in ('中点', '端')}; LL = {}
for e in json.load(open(f'{V}/events.json'))['events']:
    if e['id'] < 1000:
        for fr in json.load(open(f"{V}/ev_{e['id']}.json"))['frames']:
            if fr['lines']: LL[pd.Timestamp(fr['t'])] = [(np.array(l['p']) - [140, 36]) * [K.KX, K.KY] for l in fr['lines']]
for m in X2:
    for i in np.flatnonzero(np.nan_to_num(R['風つき', m], nan=-1) >= 50):
        if I[i] in LL: k = G['風つき', m, i]; X2[m][i] = any((SL.sides(xy, A[k], B[k], dict(xy=q, wn=np.c_[-np.diff(q[:, 1]), np.diff(q[:, 0])])) != 0).any() for q in LL[I[i]])
    for n in (1, 3):
        E = res['風つき', m, n]; E = E[~E.syn]; v = [X2[m][(I >= a) & (I <= b)] for a, b in zip(E.start, E.end)]; v = [x[x == x] for x in v]; k = [x for x in v if len(x)]; print(f'{m} {n}時間以上: {len(E)}事例、線のある{len(k)}事例のうち、②のどの時刻も線をはさまない {sum(x.mean() == 0 for x in k)}、半分以上の時刻ではさまない {sum(x.mean() <= .5 for x in k)}')
