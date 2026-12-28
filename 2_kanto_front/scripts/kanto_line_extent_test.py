"""試し(2026-12-28、ユーザーの考え「5 ℃差の組の中から前線形成関数で線を決める。問題はどこまで引くか」): 線の端の決め方を比べる。
 A 今(F > 0 かつ 温度傾度 上位20%) / B F > 0 の範囲まで / C B の線を、線と交わる 5 ℃以上の組のうち一番外側どうしの間で止める(50 km 以上)
使い方: python3 kanto_line_extent_test.py <hourly.pkl> <地点.csv> <data> <kanto_no_gradient_test.py の出力.pkl> <出力.pkl>"""
import sys; HP, SPT, D, LP, OUT = sys.argv[1:6]; sys.argv = ['x'] * 5 + ['D']
import pickle, numpy as np, pandas as pd
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_pair5_test as Q, kanto_front_line as FL
from kanto_profile_runs import flags
from kanto_profile_eval import events
from kanto_common import load_stations
P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = K.station_xy(S, N); A, B = np.triu_indices(len(N), 1); k = Q.pairs(xy); A, B = A[k], B[k]; DS = np.hypot(*(xy[A] - xy[B]).T)
L = pd.read_pickle(LP); L['len'] = L.len.astype(float); W = pd.DatetimeIndex(sorted(L.t.unique())); I = {t: i for i, t in enumerate(W)}; T = np.array([P[n].temp[~P[n].index.duplicated()].reindex(W).values for n in N]).astype(float); DT = np.round(np.abs(T[A] - T[B]) / np.minimum(DS, 10)[:, None] * 10, 3); del P
c2 = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def cross(p):   # (組, 線の区間) の交わり
    a, r, c, q = xy[A][:, None], (xy[B] - xy[A])[:, None], p[:-1][None], np.diff(p, axis=0)[None]; o = c - a; den = c2(r, q) + 1e-12; m, n = c2(o, q) / den, c2(o, r) / den; return (m >= 0) & (m <= 1) & (n >= 0) & (n <= 1)


R = []
for z in L[L.c >= 5].itertuples():
    p = np.float64(z.xy); X_ = cross(p); d = DT[:, I[z.t]]; on = X_.any(1) & np.isfinite(d); h5 = on & (d >= 5); R.append((z.t, 'AB'[z.g], z.len, on.sum(), h5.sum(), p))
    if z.g == 1 and h5.any():
        s = np.flatnonzero(X_[h5].any(0)); q = p[s[0]:s[-1] + 2]
        if FL.length(q) >= 50: x = cross(q).any(1) & np.isfinite(d); R.append((z.t, 'C', FL.length(q), x.sum(), (x & (d >= 5)).sum(), q))
R = pd.DataFrame(R, columns='t v len n n5 xy'.split()); R.to_pickle(OUT); f = flags(D); X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); E = X[X.excluded.isna()]; h = sorted({t for a, b in zip(E.start, E.end) for t in pd.date_range(a, b, freq='h')}); one = pd.Timedelta('1h'); ov = lambda P, R: np.array([bool(((R.start <= b) & (R.end >= a)).any()) for a, b in zip(P.start, P.end)]); SV = {}
J = E[E.label.notna()]
for v in 'ABC':
    r = R[R.v == v]; on = pd.Series(False, index=f.index); on[r.t.unique()] = True; SV[v] = s = events(on.values, f.index, 6); g = {t: z for t, z in r[r.t.isin(h)].groupby('t')}; mv, la = [], []
    for t in h:
        if t in g:
            p = np.concatenate(g[t].xy.tolist()); la.append(p[:, 1].mean() / K.KY + 36)
            if t + one in g: mv.append(np.median(cKDTree(np.concatenate(g[t + one].xy.tolist())).query(p)[0]))
    e = r[r.t.isin(h)]; print(v, '①〜③', len(s), '259のうち残る', ov(E, s).sum(), '目で確認済み', ov(J, s).sum(), '/', len(J), '| 今にない', (~ov(s, SV['A'])).sum(), '今から消える', (~ov(SV['A'], s)).sum(), '| 259の時刻: 線がある', round(len(g) / len(h), 3), '長さ', round(e.groupby('t').len.sum().median()), '5℃以上の組', round(e.n5.sum() / e.n.sum(), 3), '1時間の動き', round(np.median(mv), 2), '90%', round(np.quantile(mv, .9), 1), '緯度', round(np.median(la), 3))
