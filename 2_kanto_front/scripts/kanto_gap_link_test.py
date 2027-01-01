"""条件②のつながりが途中で切れる問題(2027-01-01、ユーザーの指摘「線が途切れる事例を取り逃している」)を、簡単なルールで直せるかの試し。
組の数え方: 両 = 今(5 ℃以上、暖かい側だけに海からの風) / 暖 = 冷たい側の風は問わない(暖かい側に海からの風があればよい) / 無 = 風を問わない
つなぎ方: 共 = 今(同じ地点を使う組) / 隣 = 同じ地点を使うか、網で隣どうしの地点を使う組(1区間の途切れは可) / 近40 = 組の真ん中どうしが40 km 以内 / 網 = 風を問わない5 ℃以上の組を通ってつながる(長さは数える組だけで測る)
判定: 長さ50 km 以上が、① 海からの風6時間以上の期間に1時間以上 / 3時間以上、または ①②が同時に6時間以上(1時間の途切れは可)
確かめ: その時刻の不連続線の候補(温度傾度の合計が最大。②とは別に計算)をつながりの組がはさむか、つながりの組すべてが線から20 km 以内か
使い方: python3 kanto_gap_link_test.py <hourly.pkl> <地点.csv> <data> <前の294事例の data> <線の候補 C.pkl> <出力.pkl>"""
import sys, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_profile_runs as PR, kanto_profile_events as PE, kanto_pair_span as PS, kanto_strong_lines as SL
from kanto_profile_eval import events, truth, hit
from kanto_common import load_stations
HP, SPT, D, D0, CP, OUT = sys.argv[1:7]; P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = np.asarray(K.station_xy(S, N), float); f = PR.flags(D); I = f.index; w = f.sea_cho | f.sea_tat
g = lambda k: np.array([P[n][k][~P[n].index.duplicated()].reindex(I).values for n in N], float).T; T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); del P; V, U = np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd)); A, B = PS.pairs(xy); DS = np.hypot(*(xy[A] - xy[B]).T); v, ok, h, c = PS.warm_sea(T, V, U, A, B, DS)
r = np.arange(len(I))[:, None]
with np.errstate(invalid='ignore'): warm = v & ((V[r, h] >= 1) | (-U[r, h] >= 1))
KP = {'両': ok, '暖': warm, '無': v}; M = (xy[A] + xy[B]) / 2; DM = np.hypot(*(M[:, None] - M[None]).transpose(2, 0, 1)); n = len(xy); NB = np.eye(n, dtype=bool); NB[A, B] = NB[B, A] = True
JS = (A[:, None] == A) | (A[:, None] == B) | (B[:, None] == A) | (B[:, None] == B); JN = NB[A][:, A] | NB[A][:, B] | NB[B][:, A] | NB[B][:, B]; LINK = {'共': JS, '隣': JN, '近40': DM <= 40}
MS = [('両', '共'), ('暖', '共'), ('両', '隣'), ('暖', '隣'), ('両', '近40'), ('暖', '近40'), ('両', '網'), ('無', '共')]; C = None


def longest(k, base, J):
    l = connected_components(coo_matrix(J[np.ix_(base, base)]), directed=False)[1]; o = (-1, None)
    for u in np.unique(l):
        q = np.intersect1d(base[l == u], k)
        if len(q): s = DM[np.ix_(q, q)].max(); o = (s, q) if s > o[0] else o
    return o


def hour(i):
    L = max(C[i], key=lambda z: z['w']) if C[i] else None; o = []
    if L is not None: q = np.asarray(L['q'], float); tr = cKDTree(q); m = dict(xy=q, wn=np.c_[-np.diff(q[:, 1]), np.diff(q[:, 0])])
    for p, j in MS:
        k = np.flatnonzero(KP[p][i])
        if not len(k): o.append((np.nan, np.nan, np.nan, np.nan)); continue
        s, q5 = longest(k, np.flatnonzero(v[i]) if j == '網' else k, JS if j == '網' else LINK[j])
        o.append((s, *((np.nan,) * 3 if L is None else ((SL.sides(xy, A[q5], B[q5], m) != 0).any(), (tr.query(M[q5])[0] <= 20).all(), (tr.query(M[q5])[0] <= 20).mean()))))
    return o


if __name__ == '__main__':
    C = pickle.load(open(CP, 'rb')); t = np.flatnonzero(w.values & v.any(1))
    with Pool(4) as p: O = np.array(p.map(hour, t, chunksize=100), float)
    R = {m: pd.Series(np.nan, I) for m in MS}; Q = {}
    for a, m in enumerate(MS): R[m].iloc[t] = O[:, a, 0]; Q[m] = pd.DataFrame(O[:, a], I[t], ['s', 'x', 'all', 'mean'])
    rd = lambda d: pd.read_csv(f'{d}/event_exclusions.csv', parse_dates=['start', 'end']); X0 = rd(D0); J0 = X0[X0.excluded.isna()]; SETS = {'今167': (lambda X: X[X.excluded.isna()])(rd(D)), '前294': J0, '確認57': J0[J0.label.notna()], '総観違う20': X0[X0.excluded.isin(['総観規模の前線', '局地前線ではない'])]}; TR = truth(D); PC = pd.read_csv(f'{D}/paper_cases.csv'); ts = lambda s: pd.Timestamp(s.replace('時', ':00')); PC['start'] = [ts(p.split('〜')[0]) for p in PC.期間]; PC['end'] = [ts(f"{p[:4]}-{p.split('〜')[1]}") for p in PC.期間]; SETS['論文(2009〜)'] = PC[(PC.start > '2009-11') & (PC.種類 == '局地前線')]; SETS.update({k: TR[k] for k in ('日:違う', '違う10')}); print({k: len(x) for k, x in SETS.items()})
    TY = pd.read_csv(f'{D0}/front_types.csv').set_index('event').type; syn = lambda a, b: (f.dep[a:b].dropna() >= PE.COLD_H).mean() >= PE.COLD_SHARE and f.turn[a:b].mean() <= -PE.TURN; out, EV = [], {}
    for m in MS:
        on = PS.met(w, R[m]); q = Q[m][Q[m].s >= 50]
        for rule in ('1h', '3h', '同時6h'):
            E = events((w & (R[m] >= 50)).values, I, 6) if rule == '同時6h' else PS.clusters(on)
            if rule == '3h': E = E[E.n >= 3]
            E = E[[not syn(a, b) for a, b in zip(E.start, E.end)]].reset_index(drop=True); EV[m, rule] = E; j = [bool(((E.start <= b) & (E.end >= a)).any()) for a, b in zip(J0.start, J0.end)]
            H = ((E.end - E.start) / pd.Timedelta('1h') + 1); out.append(dict(組=m[0], つなぎ=m[1], 時間=rule, 事例=len(E), **{k: hit(E, x) for k, x in SETS.items()}, 一時間だけ=int((H == 1).sum()), 長さ中央=H.median(), 線をはさむ=round(q.x.mean(), 2), 全部20km内=round(q['all'].mean(), 2), 組の20km内=round(q['mean'].mean(), 2), 線なし=round(q.x.isna().mean(), 2), 型=' '.join(f'{k[:2]}{x}' for k, x in TY.reindex(J0.event[j]).value_counts().items())))
    pd.set_option('display.width', 330); pd.set_option('display.max_columns', 40); pd.set_option('display.unicode.east_asian_width', True); print(pd.DataFrame(out).to_string()); pickle.dump(dict(R=R, Q=Q, EV=EV), open(OUT, 'wb'))
