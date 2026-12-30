"""試し(2026-12-30、ユーザー「0 m/s 以外に 0.5 m/s や 1 m/s で」)。採用していない。F は使わない。
kanto_peak_isotherm_zero_test.py(温度傾度の極大を通る等温線と、風の成分の線の中間)の 0 m/s を、LV の値(南風・東風が正)に変えたもの。1.5・2 m/s は傾向を見るため
使い方: python3 kanto_wind_level_line_test.py <hourly.pkl> <地点.csv> <data> <監視局のキャッシュ.pkl> <two.pkl> <出力.pkl>"""
import sys, pickle, time, json
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.interpolate import RegularGridInterpolator as RI
import kanto_front_line as FL, kanto_region_line_test as RT, kanto_region_mean_test as RM, kanto_edge_cut_line_test as EC, kanto_zero_wind_mean_line_test as ZW, kanto_two_line_test as TL, kanto_ridge_zero_line_test as RZ
LV = (0, .5, 1, 1.5, 2); S = TL.S


def cand(i, free=False):
    F, p, _ = RM.fields(i); T = p['T']; f = p['f']; gx, gy = FL.K.gradients(T)[2:]; X, Y = (RI(FL.AX, a, bounds_error=False) for a in (gx, gy)); WI = {t: RI(FL.AX, p[k].W, bounds_error=False) for t, k in (('南', 'fv'), ('東', 'fu'))}; o = {c: [] for c in LV}
    for c in np.arange(np.ceil(np.nanmin(T) / .5) * .5, np.nanmax(T), .5):
        for q in FL.contour(T, float(c), FL.L_MIN, f):
            x, y = X(q[:, ::-1]), Y(q[:, ::-1]); d = np.gradient(q, axis=0); n = np.c_[-d[:, 1], d[:, 0]] / np.hypot(*d.T)[:, None]; n = n * np.sign(np.nansum(n[:, 0] * x + n[:, 1] * y)); g = np.nan_to_num(f.G(q[:, ::-1])); pt = (q[:, None] + S[None, :, None] * n[:, None]).reshape(-1, 2)[:, ::-1]
            for ty, I in WI.items():
                w0 = I(pt).reshape(len(q), -1)
                for lv in LV:
                    w = w0 - lv; z = np.where((w[:, :-1] < 0) & (w[:, 1:] >= 0), S[:-1] - w[:, :-1] / np.where(w[:, 1:] == w[:, :-1], 1, w[:, 1:] - w[:, :-1]), np.nan); e = z[np.arange(len(q)), np.nan_to_num(abs(z), nan=99).argmin(1)]
                    for a, b in FL.spans(FL.bridge(q, np.isfinite(e))):
                        if FL.length(q[a:b]) < FL.L_MIN: continue
                        u, m = q[a:b], n[a:b]
                        fit = (abs(m[:, 1]).mean() >= abs(m[:, 0]).mean()) == (ty == '南')     # 線の向きと風の成分が合うか(free なら合わなくても残す)
                        if not (fit or free) or FL.behind(f, u, m): continue
                        k = np.isfinite(e[a:b]); dd = np.interp(np.arange(b - a), np.flatnonzero(k), e[a:b][k]); r = ZW.move(u, m, dd / 2); j = int(g[a:b].argmax()); M = dict(c=float(c), ty=ty, fit=fit, d=dd, hit=k.mean(), base=dict(xy=u, wn=m), xy=r, len=FL.length(u), G=float(g[a:b].mean()), top=float(g[a:b].max()), at=u[j]); v, D = EC.crossed(i, r, M)[:2]
                        if len(v) and (v / np.minimum(D, 10) * 10).max().round(3) >= 5: o[lv].append(M)
    return i, o


if __name__ == '__main__':
    HP, SPT, DD, AP, TW, OUT = sys.argv[1:7]; t0 = time.time(); RT.setup(HP, SPT, DD); _, RT.LW.AX, RT.AQ = pickle.load(open(AP, 'rb')); J, P0 = pickle.load(open(TW, 'rb')); N = P0['今の線']; I = sorted({i for v in J.values() for i in v}); P = {'今の線': N}; un = {e['id'] for e in json.load(open('../viewer/events.json'))['events'] if e.get('un')}
    with Pool(4) as pool: C = dict(pool.imap(cand, I, chunksize=16))
    for lv in LV:
        o = P[f'{lv} m/s'] = {}
        for v in J.values():
            for a, b in FL.chain([[(m['top'], m['xy']) for m in C[i][lv]] for i in v]): o[v[a]] = C[v[a]][lv][b]
    pickle.dump((J, P), open(OUT, 'wb')); print(round(time.time() - t0), '秒', flush=True); I4 = set(I[::4])
    with Pool(4) as pool: Z = pool.map(TL.rate, [(i, k, m, N[i]['xy'] if i in N else None) for k, q in P.items() for i, m in q.items() if i in I4], chunksize=32)
    X = pd.DataFrame([dict(z, i=i, k=k) for i, k, z in Z]); com = set.intersection(*(set(X.i[X.k == k]) for k in P)); c = ['気温差', '風の差', '角度', '曲がり', '長さ', '差のない組', '離れ']
    for nm, Y in (('全部', X), (f'共通 {len(com)}', X[X.i.isin(com)])): print(nm); print(Y.groupby('k')[c].mean().loc[list(P)].round(2).to_string())
    for k, q in P.items():
        s = [n for n, v in J.items() if RZ.six(q, v)]; print(k, '時刻%', round(100 * len(q) / len(I), 1), '6時間以上', len(s), '確認済み', len([n for n in s if n not in un]), '1時間の動き', np.median([FL.away(q[i]['xy'], q[i + 1]['xy']) for i in q if i + 1 in q]).round(1), '' if k == '今の線' else f"風の線まで {np.median(np.concatenate([m['d'] for m in q.values()])):.1f} km")
    print(round(time.time() - t0), '秒')
