"""等温線から DT(1 ℃)までのずれを許して、前線形成関数(F)が強い所を通す線(試し、2026-12-28。No.1 の 2009-11-04 23時に、前線ラインが風の収束の線と合わない、1 ℃くらいは許容したい、というユーザーの指摘から)。
引き方(path): 今の前線ライン(1本の等温線、温度 c)の両端の断面(左右 END km)を、気温が c±DT の範囲の中だけを通って結ぶ道のうち、∫ds/F が一番小さいもの(F が強いほど通りやすい、一番短い道。ダイクストラ法、GS km の格子)。最後に 5 km ほどの幅でならす。最短の道なので、自分と交わらない。
比べて選ばなかった方法: 等温線の点を1つずつ直角にずらす(輪ができる)、等温線の温度を場所ごとに近くの F の強い所の気温へ合わせる(収束への合い方が弱く、線が消える時刻が約5%)。
出力: 今の線との比べの表、ビューアに重ねる線(viewer/path.json)。使い方: python3 kanto_path_line_test.py <hourly.pkl> <地点.csv> <data> <viewer>"""
import sys, json, pickle
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.interpolate import RegularGridInterpolator as RI
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_front_line as FL, kanto_strong_lines as SL
from kanto_common import load_stations
DT, GS, END, EPS, FAR = 1.0, 2.5, 20, .2, 40      # ずれを許す気温(℃) / 道を探す格子(km) / 両端の断面の幅(片側、km) / F の下限(これより小さい所は、この値として通りにくさを決める) / 等温線から離れてよい距離(km)
NB = [(a, b) for a in range(-3, 4) for b in range(-3, 4) if (a, b) > (0, 0) and np.gcd(a, b) == 1]
QX, QY = np.meshgrid(np.arange(K.GX[0, 0], K.GX[0, -1] + .1, GS), np.arange(K.GY[0, 0], K.GY[-1, 0] + .1, GS)); PT = np.c_[QX.ravel(), QY.ravel()]
val = lambda Z, q: RI(FL.AX, Z, bounds_error=False)(q[:, ::-1])


def path(q, c, T, H, dt=DT):
    """等温線の点 q(温度 c)、ならした気温 T、前線形成関数 H の格子から、線の点(FL.STEP おき)。道がなければ q のまま"""
    t, f = val(T, PT), val(H, PT); n = np.flatnonzero((abs(t - c) <= dt) & np.isfinite(f) & (cKDTree(q).query(PT)[0] <= FAR)); g = np.full(len(PT), -1); g[n] = np.arange(len(n)); g = g.reshape(QX.shape); w = 1 / np.maximum(f[n], EPS); I, J, W = [], [], []; ny, nx = g.shape
    for a, b in NB:
        s, e = g[max(0, -a):ny - max(0, a), max(0, -b):nx - max(0, b)], g[max(0, a):ny - max(0, -a), max(0, b):nx - max(0, -b)]; m = (s >= 0) & (e >= 0); i, j = s[m], e[m]; I.append(i); J.append(j); W.append(np.hypot(a, b) * GS * (w[i] + w[j]) / 2)
    G = coo_matrix((np.concatenate(W), (np.concatenate(I), np.concatenate(J))), shape=(len(n),) * 2).tocsr(); P = PT[n]
    def section(k, nb):
        d = P - q[k]; v = q[nb] - q[k]; v = v / np.hypot(*v); e = np.flatnonzero((abs(d @ v) <= GS * .75) & (abs(d @ np.array([-v[1], v[0]])) <= END)); return e if len(e) else np.array([np.hypot(*d.T).argmin()])
    a, b = section(0, min(3, len(q) - 1)), section(-1, max(-4, -len(q))); ds, pr, _ = dijkstra(G, directed=False, indices=a, return_predecessors=True, min_only=True); k = b[ds[b].argmin()]; o = [k]
    if not np.isfinite(ds[k]): return q
    while pr[k] >= 0: k = pr[k]; o.append(k)
    if len(o) < 2: return q
    p = FL.resample(P[o[::-1]]); s = lambda z: gaussian_filter1d(np.r_[2 * z[0] - z[1:9][::-1], z, 2 * z[-1] - z[-9:-1][::-1]], 2)[8:-8]; return np.c_[s(p[:, 0]), s(p[:, 1])] if len(p) > 9 else p


def normal(q, b, wn):
    """線 q の点ごとの、暖かい側を向く単位ベクトル(向きは、もとの等温線 b の wn に合わせる)"""
    d = np.gradient(q, axis=0); n = np.c_[-d[:, 1], d[:, 0]] / np.maximum(np.hypot(*d.T), 1e-9)[:, None]; return n * np.where((n * wn[cKDTree(b).query(q)[1]]).sum(1).mean() >= 0, 1, -1)


def one(i):
    if H[i] not in PK: return None
    F, V, U = (K.interp(xy, z[i], mask) for z in (T, Vs, Us)); L = FL.lines(F, V, U, 0, pick=PK[H[i]])
    if not L: return None
    m = L[0]; p_ = FL.prepare(F, V, U); v, u = FL.smooth(V, FL.SIG), FL.smooth(U, FL.SIG); C = -(np.gradient(u, K.DX, axis=1) + np.gradient(v, K.DY, axis=0)) * 100; o = [H[i]]     # 収束 [10^-5/s]
    for q in (m['xy'], path(m['xy'], m['c'], p_['T'], p_['H'])):
        s = SL.sides(xy, A, B, dict(m, xy=q, wn=normal(q, m['xy'], m['wn']))); d = (T[i][A] - T[i][B]) * s; k = (s != 0) & np.isfinite(d); r = np.unwrap(np.arctan2(*np.gradient(q, axis=0).T[::-1]))
        o.append(dict(q=q, F=np.nanmean(val(p_['H'], q)), 収束=np.nanmean(val(C, q)), 発散の所の割合=np.mean(val(C, q) < 0), 長さ=FL.length(q), 今の線との離れ=np.median(cKDTree(m['xy']).query(q)[0]), 気温の幅=np.ptp(val(p_['T'], q)[np.isfinite(val(p_['T'], q))]), 曲がり=np.degrees(abs(np.diff(r)).sum()) / FL.length(q) * 100, 五度=bool(k.any() and (d / np.minimum(DS, 10) * 10)[k].max() >= SL.T_MIN)))
    return o


if __name__ == '__main__':
    HP, SPT, D, VW = sys.argv[1:5]; E = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end']); H = pd.DatetimeIndex(sorted({t for a, b in zip(E.start, E.end) for t in pd.date_range(a, b, freq='h')})); PK = FL.picks(D)
    P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = K.station_xy(S, N); mask = K.make_mask(xy); g = lambda k: np.array([P[n][k][~P[n].index.duplicated()].reindex(H).values for n in N], float).T; T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); Vs, Us = np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd)); del P
    A, B = np.triu_indices(len(N), 1); k = SL.neighbours(xy); A, B = A[k], B[k]; DS = np.hypot(*(xy[A] - xy[B]).T)
    with Pool(4) as p: R = [r for r in p.imap(one, range(len(H)), chunksize=20) if r]
    q = {n: pd.DataFrame([{a: b for a, b in r[j].items() if a != 'q'} for r in R]) for n, j in (('今の線', 1), ('道', 2))}; print(len(R)); print(pd.DataFrame({n: pd.concat([d.median(numeric_only=True).drop('発散の所の割合'), d[['発散の所の割合', '五度']].mean()]) for n, d in q.items()}).round(3).to_string()); print('収束が強まった時刻の割合', (q['道']['収束'] > q['今の線']['収束']).mean().round(3), ' 50 km未満', (q['道']['長さ'] < 50).mean().round(3))
    json.dump({f'{r[0]:%Y-%m-%d %H:%M}': [[round((x / K.KX + 140 - 138) * 1000), round((y / K.KY + 36 - 34) * 1000)] for x, y in (lambda z: z[np.unique(np.r_[0:len(z):2, len(z) - 1])])(r[2]['q'])] for r in R}, open(f'{VW}/path.json', 'w'), separators=(',', ':'))
