"""2地点の組の選び方の比べ(試し、2026-12-27、ユーザーの質問)。検出の条件は変えていない(採用 = 隣どうし(ドロネー)40 km 以内、1組以上)。
316事例の期間の前線ライン(今の条件)ごとに、線をはさむ組の気温差(案①)の最大を、結び方ごとに出す。
比べる値: 組の数・距離・相手のない地点、期間中に一度でも5 ℃に達する事例の数、線を25 km ずらした所(前線のない所のふつうの気温差)で5 ℃以上になる割合、幅10 km の理想の前線を1組以上がすべて測れる線の割合
使い方: python3 kanto_pair_methods.py <hourly.pkl> <地点.csv> <data>"""
import sys, pickle
HP, SPT, D = sys.argv[1:4]; sys.argv = sys.argv[:4] + ['', 'D']
from multiprocessing import Pool
from scipy.spatial import Delaunay, cKDTree
import numpy as np, pandas as pd
import kanto_grid as K, kanto_front_line as FL, kanto_profile_runs as PR, kanto_pair_straddle as PS
from kanto_common import load_stations


def graphs(xy):
    A, B = np.triu_indices(len(xy), 1); M = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1]); d = M[A, B]; E = {tuple(sorted((int(t[a]), int(t[b])))) for t in Delaunay(xy).simplices for a, b in ((0, 1), (1, 2), (0, 2))}; De = np.array([(int(a), int(b)) in E for a, b in zip(A, B)]); G = {f'隣どうし(ドロネー){m} km': De & (d <= m) for m in (30, 35, 40, 50)}; G['隣どうし(ドロネー)距離の制限なし'] = De
    oth = lambda f: np.array([not any(f(M[a, k], M[b, k], M[a, b]) for k in range(len(xy)) if k not in (a, b)) for a, b in zip(A, B)]); G['ガブリエル(間に別の地点がない組だけ)'] = oth(lambda p, q, r: p * p + q * q < r * r); O = np.argsort(M, 1)[:, 1:]
    for k in (3, 5): S = {tuple(sorted((i, int(j)))) for i in range(len(xy)) for j in O[i, :k]}; G[f'近い{k}地点'] = np.array([(int(a), int(b)) in S for a, b in zip(A, B)])
    for m in (20, 30, 40): G[f'{m} km 以内をすべて'] = d <= m
    return A, B, d, G


def vals(z, q, n):
    s, dl = PS.side(q, n); o = []
    for k in KS: v, c = PS.best(z, s, A[k], B[k]); o.append((v, c))
    w, c = (s > 0) & np.isfinite(z), (s < 0) & np.isfinite(z)   # 線の点ごとに、両側の一番近い地点
    if w.any() and c.any(): i, j = (np.flatnonzero(m)[cKDTree(xy[m]).query(q[2:-2])[1]] for m in (w, c)); r = np.hypot(*(xy[i] - xy[j]).T); v = ((z[i] - z[j]) / np.minimum(r, 10) * 10)[r <= 40]; o.append((v.max(), len(v)) if len(v) else (np.nan, 0))
    else: o.append((np.nan, 0))
    w, c = w & (dl <= 25), c & (dl <= 25); o.append((z[w].mean() - z[c].mean(), 1) if w.any() and c.any() else (np.nan, 0)); return o


def one(i):
    F, V, U = (K.interp(xy, z[i], mask) for z in (T, Vs, Us)); o = []
    for m in FL.lines(F, V, U, [G13], 50):
        q, n = m['xy'], m['wn']; s, _ = PS.side(q, n); u = n.mean(0); u /= np.hypot(*u); I_ = np.clip(s / 10 + .5, 0, 1); I_[~np.isfinite(T[i])] = np.nan; a, b, c, e = vals(T[i], q, n), vals(I_, q, n), vals(T[i], q - 25 * u, n), vals(T[i], q + 25 * u, n)
        ide = [np.nanmax(np.r_[0, [abs(I_[A[k]] - I_[B[k]])[s[A[k]] * s[B[k]] < 0].max(initial=0)]]) for k in KS] + [np.nan, np.nan]
        for x, nm in enumerate(NM): o.append((H[i], nm, a[x][0], a[x][1], c[x][0], e[x][0], ide[x]))
    return o


if __name__ == '__main__':
    P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = PS.xy = K.station_xy(S, N); mask = K.make_mask(xy); A, B, d, G = graphs(xy); KS = [np.flatnonzero(k) for k in G.values()]; NM = [*G, '線の両側の一番近い地点(40 km 以内)', '線から25 km 以内の平均の差']; G13 = PR.threshold(D)
    M = np.sort(np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1]), 1)[:, 1]; print('地点の間隔: 一番近い地点まで 中央値', M.mean().round(1), '(平均)', np.median(M).round(1), ' 隣どうし 40 km 以内 中央値', np.median(d[G['隣どうし(ドロネー)40 km']]).round(1), '平均', d[G['隣どうし(ドロネー)40 km']].mean().round(1)); from scipy.spatial import ConvexHull; ar = ConvexHull(xy).volume; print('面積から √(A/N)', np.sqrt(ar / len(N)).round(1))
    X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); H = pd.DatetimeIndex(sorted({t for a, b in zip(X.start, X.end) for t in pd.date_range(a, b, freq='h')})); g = lambda k: np.array([P[n][k][~P[n].index.duplicated()].reindex(H).values for n in N]).T.astype(float); T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); del P; Vs, Us = np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd))
    with Pool(3) as p: R = pd.DataFrame(sum(p.map(one, range(len(H)), chunksize=50), []), columns='t m v n cm cp ideal'.split())
    O = []
    for x, nm in enumerate(NM):
        r = R[R.m == nm]; c = r.groupby('t').v.max(); mx = np.array([c[a:b].max() for a, b in zip(X.start, X.end)]); X3 = X.event.values <= 300; k = KS[x] if x < len(KS) else None; sh = r[['cm', 'cp']].stack(); O.append(dict(結び方=nm, 組=len(k) if k is not None else '-', 距離=round(np.median(d[k]), 1) if k is not None else '-', 相手なし=len(N) - len(set(A[k]) | set(B[k])) if k is not None else '-', はさむ組=r.n.median(), はさむ組なし=round((r.n == 0).mean() * 100, 1), 差の中央値=round(r.v.median(), 2), 達する316=int((mx >= 5).sum()), 達する300=int((mx[X3] >= 5).sum()), 理想=round((r.ideal > .99).mean() * 100) if k is not None else '-', 線5=round((r.v >= 5).mean() * 100), ずらし5=round((sh >= 5).mean() * 100)))
    pd.options.display.width = 260; pd.options.display.max_columns = 30; print(pd.DataFrame(O).to_string(index=False))
