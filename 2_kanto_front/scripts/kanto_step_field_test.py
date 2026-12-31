"""試し(2026-12-30、ユーザーの質問「風も気温も矩形にしたほうが検出しやすいのでは」)。採用していない。
A 人工の前線(explain_interp_wind.py と同じ。東西、幅5 km)の位置のずれを、矩形(各格子を一番近い地点の値にする = 地点の間の真ん中で急に変わる)と、今の補間 + 前線形成関数の最大で比べる。
B 今の事例の線がある時刻で、60地点の気温・南風・東風(それぞれ標準偏差で割る)を2グループに分ける(k-means。2つの一定値 = 矩形をあてはめるのと同じ)。境目 = 所属(0/1)を補間して10 kmの幅でならした 0.5 の線のうち一番長いもの。
使い方: python3 kanto_step_field_test.py <hourly.pkl> <地点.csv> <viewer> <出力.pkl>"""
import sys, json, pickle, warnings; warnings.filterwarnings('ignore')
from multiprocessing import Pool
import numpy as np, pandas as pd, contourpy
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_front_line as FL, kanto_strong_lines as SL
from kanto_common import load_stations
HP, SPT, VW, OUT = sys.argv[1:5]
P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = K.station_xy(S, N); mask = K.make_mask(xy); XG, YG = (K.LON - 140) * K.KX, (K.LAT - 36) * K.KY
xk = lambda q: (np.asarray(q, float) - [140, 36]) * [K.KX, K.KY]; I, J = np.triu_indices(len(N), 1); nb = SL.neighbours(xy); I, J = I[nb], J[nb]; LEN = lambda q: np.hypot(*np.diff(q, axis=0).T).sum()


def lines_now():
    o = []
    for e in json.load(open(f'{VW}/events.json'))['events']:
        if 'gk' not in e: continue
        for f in json.load(open(f"{VW}/ev_{e['id']}.json"))['frames']:
            L = [l for l in f['lines'] if l.get('ok') == 1]
            if f['in'] and L: o.append((e['id'], pd.Timestamp(f['t']), xk(L[0]['p'])))
    return o


def groups(T, V, U):
    """2グループ。戻り値 = 暖気の地点(True)、使える地点"""
    ok = np.isfinite(T) & np.isfinite(V) & np.isfinite(U); Z = np.c_[T, V, U][ok]; Z = (Z - Z.mean(0)) / Z.std(0); g = Z[:, 0] > 0
    for _ in range(100):
        a = np.array([((Z - Z[g == k].mean(0)) ** 2).sum(1) for k in (0, 1)]); h = a[1] < a[0]
        if (h == g).all() or h.all() or not h.any(): break
        g = h
    if Z[g, 0].mean() < Z[~g, 0].mean(): g = ~g
    o = np.zeros(len(T), bool); o[ok] = g; return o, ok


def border(g, ok):
    W = FL.smooth(K.interp(xy, np.where(ok, g.astype(float), np.nan), mask), FL.SIG); q = [l for l in contourpy.contour_generator(XG, YG, np.ma.masked_invalid(W)).lines(.5) if len(l) > 3]; return sorted(q, key=LEN)[::-1]


def one(a):
    ev, t, q = a; T, V, U = A.sel(t); g, ok = groups(T, V, U); B = border(g, ok); d = dict(ev=ev, t=t, warm=int(g.sum()), n=int(ok.sum()), nl=len(B), long=sum(LEN(b) >= 50 for b in B)); r = lambda v: (v - v[ok & ~g].mean()) / (v[ok & g].mean() - v[ok & ~g].mean())
    x = r(T)[ok]; d.update(midT=np.mean((x > 1 / 3) & (x < 2 / 3)), dT=T[ok & g].mean() - T[ok & ~g].mean()); c = ok[I] & ok[J] & (g[I] != g[J]); d.update(jump=np.median((np.abs(T[I] - T[J]))[c]) if c.any() else np.nan)
    if B: b = B[0]; d.update(len=LEN(b), crook=LEN(b) / max(np.hypot(*(b[-1] - b[0])), 1), away=np.median(cKDTree(FL.resample(b)).query(q)[0]), near=min(np.median(cKDTree(FL.resample(z)).query(q)[0]) for z in B))
    return d, (g, B)


class Data:
    def __init__(s, IX): f = lambda k: np.array([P[n][k][~P[n].index.duplicated()].reindex(IX).values for n in N], float).T; s.p = {t: i for i, t in enumerate(IX)}; s.T = f('temp'); w, d = f('ws'), np.radians(f('wd')); s.V = np.where(w == 0, 0, -w * np.cos(d)); s.U = np.where(w == 0, 0, -w * np.sin(d))
    def sel(s, t): i = s.p[t]; return s.T[i], s.V[i], s.U[i]


def synth():
    import explain_interp_wind as E; Y = YG; tr = cKDTree(xy); k = tr.query(np.c_[K.GX.ravel(), K.GY.ravel()])[1].reshape(K.GX.shape); fine = np.linspace(Y[0], Y[-1], 1500); o = []
    for y0 in np.arange(-55, -14, 2.):
        T, V, p = E.run(y0); v = E.step(xy[:, 1], y0, E.TN, E.TS)
        for c in E.COL:
            ok = np.isfinite(p['T'][:, c])
            if ok.sum() < 20 or Y[ok].min() > y0 - 25: continue
            s = v[tr.query(np.c_[np.full(1500, XG[c]), fine])[1]]; F = np.nan_to_num(p['H'][ok, c]); m = (E.TN + E.TS) / 2; z = lambda y, q: E.zero(y, q - m); y = Y[ok]; pk = y[F.argmax()]; w = np.clip(F, 0, None) * (abs(y - pk) <= 10); o.append((z(fine, s) - y0, (w * y).sum() / w.sum() - y0, z(y, p['T'][ok, c]) - y0))
    o = np.array(o); print('A 本数', len(o)); [print('  ', n, '中央', np.nanmedian(x).round(1), 'ずれの大きさ 中央・90%', np.nanpercentile(abs(x), [50, 90]).round(1)) for n, x in zip(('矩形(一番近い地点)', '今: Fの重心', '今: 補間した気温の真ん中'), o.T)]


if __name__ == '__main__':
    sys.argv = [sys.argv[0], HP, SPT, '-']; synth(); L = lines_now(); A = Data(pd.DatetimeIndex(sorted({t for _, t, _ in L})))
    with Pool(4) as p: R = p.map(one, L, chunksize=20)
    Z = pd.DataFrame([r[0] for r in R]); pickle.dump((Z, [r[1] for r in R], N, xy), open(OUT, 'wb')); print('B 時刻', len(Z)); print(Z[['warm', 'n', 'nl', 'long', 'midT', 'dT', 'jump', 'len', 'crook', 'away', 'near']].describe(percentiles=[.1, .5, .9]).round(2).loc[['mean', '10%', '50%', '90%']].to_string()); print('線が2本以上', (Z.nl > 1).mean().round(2), '50 km以上が2本以上', (Z.long > 1).mean().round(2), '今の線と10 km以内', (Z.away <= 10).mean().round(2), '曲がった線', (Z.crook >= 1.5).mean().round(2))
