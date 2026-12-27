"""温度傾度の細かさを上げる案を比べる(試し、2026-12-27、ユーザーの案: 大気汚染の測定局(AEROS)の気温を足す)。検出の条件には使わない。
比べる場 = a アメダス60地点・検出と同じならし / b アメダス・ならしなし(smoothing 0) / c アメダス + 測定局・検出と同じならし / d アメダス + 測定局・ならしなし
1 理想の前線(kanto_gradient_scale.ideal と同じ置き方、5℃/10 km)で、線の平均の温度傾度(その方法での「定義の下限」)。近くで最大の値と、線をはさむ30 km の気温差でも比べる
2 実際の事例で、検出した線(アメダス)の上の温度傾度の平均。線を寒気側へ25 km ずらした所(前線でない所)でも測る。測定局の気温は癖(事例でない時刻の、補間したアメダスとの差の中央値)を引き、正時をはさむ2時間の平均
使い方: python3 kanto_gradient_network.py <hourly.pkl> <地点.csv> <event_exclusions.csv> <出力.csv> <aeros_load の出力.pkl ...>"""
import sys, pickle
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.interpolate import RegularGridInterpolator as RI
import kanto_grid as K, kanto_front_line as FL
from kanto_common import load_stations
AX = (K.GY[:, 0], K.GX[0]); THR = 13.0; NM = 'abcd'


def grads(p, T, pa, Ta):
    """4つの場の (気温, 温度傾度)"""
    def f(x, v, s): F = K.interp(x, v, mask, s); return F, K.gradients(F)[0]
    q, V = np.r_[p, pa], np.r_[T, Ta]; return [f(p, T, K.SMOOTH), f(p, T, 0), f(q, V, K.SMOOTH), f(q, V, 0)]


def on(FG, q, n):
    """線 q(暖かい側への単位ベクトル n)での: 線の上の温度傾度 / 線に直角に±7.5 km の中で一番大きい温度傾度 / 線をはさむ30 km(±15 km)の気温差。それぞれ線の平均"""
    F, G = FG; g, f = (RI(AX, Z, bounds_error=False) for Z in (G, F)); a = lambda h, d: h((q + d * n)[:, ::-1]); m = np.array([a(g, d) for d in np.arange(-7.5, 7.6, 2.5)]); ok = np.isfinite(m).all(0); d = a(f, 15) - a(f, -15); d = d[np.isfinite(d)]
    return [m[3][ok].mean(), m[:, ok].max(0).mean(), d.mean() if len(d) > 4 else np.nan] if ok.sum() > 8 else [np.nan] * 3


def ideal(pa, DT=5, W=10):
    o = []
    for a in np.radians(np.arange(0, 180, 30)):
        n = np.array([np.cos(a), np.sin(a)])
        for c in np.arange(-90, 91, 12):
            f = lambda x: 5 + DT * np.clip((x @ n - c) / W + .5, 0, 1); s = xy @ n - c; l = np.arange(-150, 150, 2.5); L = c * n + l[:, None] * np.array([-n[1], n[0]])
            if min((s > 10).sum(), (s < -10).sum()) < 8: continue
            k = np.isfinite(RI(AX, np.where(mask, 1.0, np.nan), bounds_error=False)(L[:, ::-1]))
            if k.sum() * 2.5 >= 60: o.append([on(G, L[k], n[None]) for G in grads(xy, f(xy), pa, f(pa))])
    return np.nanmedian(o, axis=0)


def year(ap):
    Q = pd.read_pickle(ap); S = Q['st']; S = S[S.alt.fillna(0) <= 200]; X = Q['TEMP']; X = ((X + X.shift(-1)) / 2)[[c for c in X.columns if c in S.index and np.isfinite(S.lat[c])]]; y = X.index[0].year; I = pd.date_range(f'{y}-11-01', f'{y + 1}-03-31 23:00', freq='h').intersection(X.index); X = X.loc[I]; X = X[X.columns[X.notna().mean() > .7]]
    p = np.c_[(S.lon[X.columns] - 140) * K.KX, (S.lat[X.columns] - 36) * K.KY]; at = lambda t: RI(AX, K.interp(xy, AT.loc[t].values.astype(float), mask), bounds_error=False)(p[:, ::-1]); ev = E[(E.start >= f'{y}-11-01') & (E.start < f'{y + 1}-04-01')]; z = np.zeros(len(I), bool)
    for e in ev.itertuples(): z |= (I >= e.start) & (I <= e.end)
    r = np.random.default_rng(y).choice(np.flatnonzero(~z), 200, replace=False); d = np.array([X.loc[I[k]].values.astype(float) - at(I[k]) for k in r]); b = np.nanmedian(d, axis=0); sd = np.nanmedian(np.abs(d - b), axis=0) * 1.48; k = np.isfinite(b) & (sd < 1.5); X, p, b = X[X.columns[k]], p[k], b[k]   # 補間の範囲外と、ばらつきの大きい局は使わない
    _, u = np.unique(np.round(p, 1), axis=0, return_index=True); X, p, b = X[X.columns[u]], p[u], b[u]; ref = ideal(p); o = []
    for e in ev.itertuples():
        for t in pd.date_range(e.start, e.end, freq='h'):
            if t not in X.index or t not in AT.index: continue
            T, V, U = (q.loc[t].values.astype(float) for q in (AT, AV, AU)); F = K.interp(xy, T, mask); L = FL.lines(F, K.interp(xy, V, mask), K.interp(xy, U, mask), [THR])
            if not L: continue
            G = grads(xy, T, p, X.loc[t].values.astype(float) - b)
            for sh in (0, 25): P, n = (np.concatenate(z) for z in ([m['xy'] - sh * m['wn'] for m in L], [m['wn'] for m in L])); o.append((e.event, t, sh, *np.ravel([on(x, P, n) for x in G])))
    return y, len(p), ref, o


if __name__ == '__main__':
    A = pickle.load(open(sys.argv[1], 'rb')); S0 = load_stations(sys.argv[2]); names = [n for n in S0 if n in A]; xy = K.station_xy(S0, names); mask = K.make_mask(xy); E = pd.read_csv(sys.argv[3], parse_dates=['start', 'end']); E = E[(E.event <= 300) & E.excluded.isna()]
    g = lambda c: pd.DataFrame({n: A[n][~A[n].index.duplicated()][c]['2009-10-31':'2025-04-02'] for n in names}); AT, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); del A; AV, AU = (-ws * f(wd) for f in (np.cos, np.sin)); AV, AU = AV.mask(ws == 0, 0.0), AU.mask(ws == 0, 0.0)
    with Pool(4) as pool: R = pool.map(year, sys.argv[5:], chunksize=1)
    ref = np.array([r[2] for r in R]); print('足した測定局の数', min(r[1] for r in R), '〜', max(r[1] for r in R)); Q = ('線の上の傾度', '近くで最大の傾度', '30 km の気温差'); C = [f'{k}{q}' for k in NM for q in range(3)]; rf = {i: r[2] for r in R for i in {q[0] for q in r[3]}}
    B = pd.DataFrame(sum([r[3] for r in R], []), columns=['event', 't', 'shift', *C]); B.to_csv(sys.argv[4], index=False)
    for q in range(3):
        print(Q[q]); print('  理想の前線(段差5℃、幅10 km)', dict(zip(NM, np.median(ref[:, :, q], axis=0).round(1).tolist())))
        for sh, b in B.groupby('shift'): m = b.groupby('event')[C].median(); print(f'  実際、ずらし {sh} km: 事例の中央値', {k: round(m[f'{k}{q}'].median(), 1) for k in NM}, ' 理想の値以上の事例', {k: sum(m[f'{k}{q}'][i] >= rf[i][j][q] for i in m.index) for j, k in enumerate(NM)}, '/', len(m))
