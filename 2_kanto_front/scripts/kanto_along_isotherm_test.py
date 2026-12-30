"""試し(2026-12-30、ユーザー「もう少し等温線に沿わせたい。ただ風の境目も拾いたい」)。採用していない。今の線(等温線と風 1 m/s の線の、点ごとの中間)と比べる。
平行移動   等温線の形のまま、風の線までの離れの平均の半分だけ、線に直角に動かす(形 = 等温線、位置 = 中間)
中間の気温 今の線(中間の線)の上の平均気温の等温線(中間の線の範囲だけ)
近い等温線 風 1 m/s の線までの離れの平均が一番小さい等温線そのもの(中間は取らない)
等温線だけ 今の線のもとの等温線(風の境目へ寄せない)
使い方: python3 kanto_along_isotherm_test.py <hourly.pkl> <地点.csv> <data> <監視局のキャッシュ.pkl> <tune.pkl> <候補のキャッシュ.pkl> <出力.pkl>"""
import sys, os, pickle, time
from functools import partial
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
import kanto_front_line as FL, kanto_region_line_test as RT, kanto_region_mean_test as RM, kanto_two_line_test as TL, kanto_wind_level_line_test as WL, kanto_ridge_zero_line_test as RZ, kanto_zero_wind_mean_line_test as ZW, kanto_edge_cut_line_test as EC
from scipy.interpolate import RegularGridInterpolator as RI
WL.LV = (1,)


def parallel(m):
    u, n = m['base']['xy'], FL.normal(m['base']['xy'], m['base']['xy'], m['base']['wn']); q = u + np.mean(m['d']) / 2 * np.array([FL.along(n[:, 0], 10), FL.along(n[:, 1], 10)]).T; return FL.resample(np.c_[FL.along(q[:, 0], FL.SIG / FL.STEP), FL.along(q[:, 1], FL.SIG / FL.STEP)])


def midtemp(a):
    i, m = a; F, p, _ = RM.fields(i); T, f, z = p['T'], p['f'], m['xy']; c = float(np.nanmean(RI(FL.AX, T, bounds_error=False)(z[:, ::-1]))); best = None; tr = cKDTree(z)
    for q in FL.contour(T, c, 20, f):
        d, j = tr.query(q); on = (d <= 20) & (j > 0) & (j < len(z) - 1)
        for a_, b_ in FL.spans(FL.bridge(q, on)):
            if best is None or FL.length(q[a_:b_]) > FL.length(best): best = q[a_:b_]
    return i, None if best is None or len(best) < 5 else best


def wdist(a):
    """線から風 1 m/s の線までの離れの絶対値の平均(km。±20 km にない点は除く)と、線の両側(15 km)の風の成分"""
    i, k, m = a; F, p, _ = RM.fields(i); n = FL.normal(m['xy'], m['base']['xy'], m['base']['wn']); W = p['fv' if m['ty'] == '南' else 'fu'].W; w = RI(FL.AX, W, bounds_error=False); z = WL.S; v = w((m['xy'][:, None] + z[None, :, None] * n[:, None]).reshape(-1, 2)[:, ::-1]).reshape(len(n), -1) - 1; x = np.where((v[:, :-1] < 0) & (v[:, 1:] >= 0), z[:-1] + .5, np.nan); d = np.nanmin(np.where(np.isfinite(x), abs(x), np.inf), 1); d = d[np.isfinite(d)]; g = p['f'].G(m['xy'][:, ::-1]); return i, k, dict(風線まで=d.mean() if len(d) else np.nan, 傾度=float(np.nanmean(g)) / 10)


if __name__ == '__main__':
    HP, SPT, DD, AP, TW, CP, OUT = sys.argv[1:8]; t0 = time.time(); RT.setup(HP, SPT, DD); _, RT.LW.AX, RT.AQ = pickle.load(open(AP, 'rb')); J, P0 = pickle.load(open(TW, 'rb')); I = sorted({i for v in J.values() for i in v}); M = P0['平均・自由']
    with Pool(4) as pool:
        if os.path.exists(CP): C = pickle.load(open(CP, 'rb'))
        else: C = {i: o[1] for i, o in pool.imap(partial(WL.cand, free=True), I, chunksize=16)}; pickle.dump(C, open(CP, 'wb'))
        near = {}
        for v in J.values():
            for a, b in FL.chain([[(TL.R - abs(m['d']).mean(), m['base']['xy']) for m in C[i]] for i in v]): m = C[v[a]][b]; near[v[a]] = dict(m, xy=m['base']['xy'])
        mt = dict(pool.map(midtemp, list(M.items()), chunksize=16)); P = {'今の線': M, '平行移動': {i: dict(m, xy=parallel(m)) for i, m in M.items()}, '中間の気温': {i: dict(M[i], xy=q) for i, q in mt.items() if q is not None}, '近い等温線': near, '等温線だけ': {i: dict(m, xy=m['base']['xy']) for i, m in M.items()}}; pickle.dump((J, P), open(OUT, 'wb')); print(round(time.time() - t0), '秒', flush=True)
        I4 = set(I[::4]); Z = pool.map(TL.rate, [(i, k, m, M[i]['xy'] if i in M else None) for k, q in P.items() for i, m in q.items() if i in I4], chunksize=32); W = {(i, k): r for i, k, r in pool.map(wdist, [(i, k, m) for k, q in P.items() for i, m in q.items() if i in I4], chunksize=32)}
    X = pd.DataFrame([dict(z, **W[i, k], i=i, k=k) for i, k, z in Z]); com = set.intersection(*(set(X.i[X.k == k]) for k in P)); c = ['角度', '横切り', '風線まで', '風の差', '気温差', '傾度', '差のない組', '組5', '曲がり', '長さ', '離れ']
    print('共通', len(com)); print(X[X.i.isin(com)].groupby('k')[c].mean().loc[list(P)].round(2).to_string())
    for k, q in P.items(): mv = np.array([FL.away(q[i]['xy'], q[i + 1]['xy']) for i in q if i + 1 in q]); print(k, '時刻%', round(100 * len(q) / len(I), 1), '6時間以上', sum(RZ.six(q, v) for v in J.values()), '1時間の動き', np.median(mv).round(1), '10 km超', (mv > 10).mean().round(2))
    print(round(time.time() - t0), '秒')
