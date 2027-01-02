"""②で数えた組をそのまま使って線を引く案(2027-01-02)。等温線(0.5 ℃おき、10 kmの幅でならした気温)のうち、数えた組を横切る所をつなぐ(横切る点の間が JOIN km 以内ならつなぐ。20 km、50 km、制限なしを比べる)。風の境目・熊谷・海の側の決まりは使わない(②が暖かい側の海からの風と風の食い違いを見ているため)。
選び方: 続く時刻の離れ20 km以内のつながりのうち、横切る組の数の合計が一番多いもの(同数なら温度傾度の合計)。今の線と同じ物差しで比べる。
使い方: python3 kanto_pair_isotherm_test.py <hourly.pkl> <地点.csv> <data> <match_test の出力.pkl> <候補.pkl> <出力.pkl>"""
import sys, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_front_line as FL, kanto_pair_count as PC, kanto_profile_runs as PR
from kanto_common import load_stations
from kanto_line_pair_match_test import crossed


def hits(q, a, b):
    """線 q が線分 a-b と交わる点の、線に沿った番号"""
    c = lambda o, u, v: (u[..., 0] - o[..., 0]) * (v[..., 1] - o[..., 1]) - (u[..., 1] - o[..., 1]) * (v[..., 0] - o[..., 0]); u, v = q[:-1], q[1:]; return np.flatnonzero((c(u, v, a) * c(u, v, b) < 0) & (c(a, b, u) * c(a, b, v) < 0))


def one(i):
    F = K.interp(xy, T[i], mask); o = []; j = np.flatnonzero(ok[i]); a, b = h[i, j], c[i, j]
    if np.isnan(F).all() or not len(j): return o
    S = FL.smooth(F, FL.SIG); f = FL.Field(F, S)
    for t in np.arange(np.ceil(np.nanmin(S) / FL.STEP_T) * FL.STEP_T, np.nanmax(S), FL.STEP_T):
        for q in FL.contour(S, float(t), FL.L_SEG, f):
            k = sorted({int(x) for n in np.flatnonzero(crossed(xy, a, b, q)) for x in hits(q, xy[a[n]], xy[b[n]])})
            if len(k) < 2: continue
            for g in np.split(k, np.flatnonzero(np.diff(k) * FL.STEP > JOIN) + 1):
                u = q[g[0]:g[-1] + 2]
                if FL.length(u) < FL.L_SEG: continue
                G = float(np.nan_to_num(f.G(u[:, ::-1])).mean()); L = FL.length(u); x = crossed(xy, a, b, u); o.append(dict(w2=x.sum() + G * L / 1e7, q=u.astype(np.float32), x=int(x.sum()), G=G, len=L, c=float(t)))
    return o


def score(nm, L):
    fr, cx, ln, G, jp = [], [], [], [], []; pv = None
    for i, e in zip(I, Z.ev):
        m = L.get(i); j = np.flatnonzero(ok[i])
        if m is None: fr.append(np.nan); pv = None; continue
        fr.append((cKDTree(m['q']).query((xy[h[i, j]] + xy[c[i, j]]) / 2)[0] > 20).sum()); cx.append(crossed(xy, h[i, j], c[i, j], m['q']).sum()); ln.append(m['len']); G.append(m['G'])
        if pv and pv[0] == i - 1 and pv[1] == e: jp.append(FL.away(m['q'], pv[2]))
        pv = (i, e, m['q'])
    y = Z.assign(f=fr).dropna(subset='f'); e = y.groupby('ev')[['n', 'f']].sum(); r = e.f / e.n; jp = np.array(jp)
    print(nm, '| 線のある時刻', len(y), '/', len(Z), '横切る組', f'{sum(cx) / Z.n.sum():.1%}', '20 km超離れた組', f'{y.f.sum() / y.n.sum():.1%}', '半分以上離れる事例', r.index[r >= .5].tolist(), '長さ', np.percentile(ln, [25, 50, 75]).round(), '50 km未満', f'{np.mean(np.array(ln) < 50):.0%}', '温度傾度', np.median(G).round(1), '1時間の離れ', np.median(jp).round(1), '20 km超', f'{(jp > 20).mean():.1%}', '線のない事例', len(set(Z.ev) - set(y.ev)), flush=True)


if __name__ == '__main__':
    HP, SPT, D, MP, CP, OUT = sys.argv[1:7]; Z, cur, _, far = pickle.load(open(MP, 'rb')); H = PR.flags(D).index; P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = np.asarray(K.station_xy(S, N), float); mask = K.make_mask(xy); g = lambda k: np.array([P[n][k][~P[n].index.duplicated()].reindex(H).values for n in N], float).T; T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); del P
    V, U = np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd)); _, _, ok, h, c = PC.counted(T, V, U, xy, *PC.net(S, N, xy)); I = [H.get_loc(t) for t in Z.t]
    O = pickle.load(open(CP, 'rb')); A_ = {i: dict(O[i][cur[i]]) for i in I if cur[i] >= 0}; del O
    score('今の線', A_); ALL = {}
    for JOIN in (20, 50, 1e9):
      with Pool(4) as p: R = dict(zip(I, p.map(one, I, chunksize=8)))
      on = np.zeros(len(H), bool); on[I] = [len(R[i]) > 0 for i in I]; sel = {k: R[k][m] for r in map(PR.pick_run, [(a, [[(m['w2'], m['q']) for m in R.get(i, [])] for i in range(a, b)]) for a, b in PR.runs_of(on)]) for x in r for k, m in x}
      score(f'②の組をつなぐ等温線(途切れ {JOIN:.0f} kmまで)', sel); d = [np.median(cKDTree(sel[i]['q']).query(A_[i]['q'])[0]) for i in I if i in sel and i in A_]; print('2つの線の離れ(中央値) 四分位', np.percentile(d, [25, 50, 75, 90]).round(1)); ALL[JOIN] = sel
    pickle.dump((Z, A_, ALL), open(OUT, 'wb'))
