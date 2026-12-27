"""前線帯がアメダスの地点にまたがると、隣どうしの組では気温差の一部しか測れない、という点の確かめ(試し、2026-12-27、ユーザーの指摘)。検出の条件は変えていない。
線 = 温度傾度の下限なしの前線ライン(kanto_pair5_test.py の G0)。組 = 隣どうし(D)、差 = 案①(10 km より近い組だけ ℃/10 km)。
1) 理想の前線: 実際の線を中心に、幅 W km(5・10)で気温が直線的に変わり、その外では一定の気温を地点に置き、線をはさむ組で測れる割合(全体の気温差に対する最大の組の割合)を出す
2) 飛ばす: 線から BUF km 以内の地点(前線帯の中かもしれない地点)を除いて、残りの地点で隣どうしを結び直す(ドロネー、40 km 以内)
3) 比べる相手: 同じ線を、冷たい側・暖かい側へ 25 km ずらした所で同じことをする(前線のない所のふつうの気温差)
使い方: python3 kanto_pair_straddle.py <hourly.pkl> <地点.csv> <data> <出力.csv.gz>"""
import sys, pickle
HP, SPT, D, OUT = sys.argv[1:5]; sys.argv = sys.argv[:5] + ['D']
from multiprocessing import Pool
import numpy as np, pandas as pd
import kanto_grid as K, kanto_front_line as FL, kanto_profile_runs as PR, kanto_pair5_test as Q
from kanto_common import load_stations
BUF = (3, 5, 7)


def side(q, n):
    d = np.hypot(xy[:, None, 0] - q[None, :, 0], xy[:, None, 1] - q[None, :, 1]); j = d.argmin(1); s = ((xy - q[j]) * n[j]).sum(1); s[(j < 2) | (j > len(q) - 3)] = np.nan; return s, d.min(1)


def best(z, s, A, B):
    """線をはさむ組の差(案①)の最大と、その組の数"""
    k = s[A] * s[B] < 0; A, B = A[k], B[k]; v = (z[A] - z[B]) * np.sign(s[A]) / np.minimum(np.hypot(*(xy[A] - xy[B]).T), 10) * 10; v = v[np.isfinite(v)]; return (round(float(v.max()), 3) if len(v) else np.nan), len(v)


def skip(near):
    k = np.flatnonzero(~near); a, b = np.triu_indices(len(k), 1); c = Q.pairs(xy[k]); return k[a[c]], k[b[c]]


def one(i):
    F, V, U = (K.interp(xy, z[i], mask) for z in (T, Vs, Us)); o = []
    for m in FL.lines(F, V, U, [0.0], 50):
        q, n = m['xy'], m['wn']; s, d = side(q, n); r = [H[i], 0, m['len'], m['G'], m['dv'], m['de'], m['lat'], m['lon'], *best(T[i], s, A0, B0)]; k = s[A0] * s[B0] < 0; r.append(int((k & (d[A0] > 5) & (d[B0] > 5)).sum()))
        P = [skip(d <= b) for b in BUF]; r += [best(T[i], s, *p)[0] for p in P]
        for W in (5, 10): z = np.clip(s / W + .5, 0, 1); z[~np.isfinite(T[i])] = np.nan; x = (z[A0] - z[B0]) * np.sign(s[A0]); x = x[k & np.isfinite(x)]; r += [x.max() if len(x) else np.nan, np.mean(x > .99) if len(x) else np.nan, np.max([0, *[best(z, s, *P[1])[0]]])]
        u = n.mean(0); u /= np.hypot(*u)
        for g in (-25, 25): s2, d2 = side(q + g * u, n); r += [best(T[i], s2, A0, B0)[0], best(T[i], s2, *skip(d2 <= 5))[0]]
        o.append(r)
    return o


if __name__ == '__main__':
    f = PR.flags(D); I = f.index; w = (f.sea_cho | f.sea_tat).values; H = I[w]; P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = K.station_xy(S, N); mask = K.make_mask(xy); g = lambda k: np.array([P[n][k][~P[n].index.duplicated()].reindex(H).values for n in N]).T; T, ws, wd = g('temp').astype(float), g('ws'), np.radians(g('wd')); del P; Vs, Us = np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd)); A0, B0 = np.triu_indices(len(N), 1); k = Q.pairs(xy); A0, B0 = A0[k], B0[k]
    with Pool(4) as p: R = pd.DataFrame(sum(p.map(one, range(len(H)), chunksize=60), []), columns='t k len G dv de lat lon c1 pairs clean s3 s5 s7 i5 full5 j5 i10 full10 j10 cm cms cp cps'.split())
    R.round(3).to_csv(OUT, index=False); print(len(H), len(R))
