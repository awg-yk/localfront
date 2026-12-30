"""試し(2026-12-30、ユーザー「温度傾度の大きいところの線と、東西・南北成分の 0 m/s の線の足し合わせ」)。採用していない。F も等温線も使わない。
温度傾度の線 = 10 km でならした気温の |∇T| の尾根(温度が変わる向きに見て、傾度が一番大きくなる所)。0 m/s の線が断面の ±20 km の中にある所が 50 km 以上続く部分(20 km までの途切れは可)を残し、温度傾度の合計(平均 × 長さ)が最大の1本。線 = 2本の真ん中。
寄せ版 = 途切れない作り方: 温度傾度の合計が最大の等温線(0 m/s の線と並ぶもの)の点を、線を横切る向き ±20 km の中で温度傾度が最大の所へ移し、線に沿って 10 km でならす。0 m/s の線は、移した線から測り直す
ほかの条件(熊谷・5 ℃以上の組・続く時刻 20 km 以内)は kanto_two_line_test.py と同じ
使い方: python3 kanto_ridge_zero_line_test.py <hourly.pkl> <地点.csv> <data> <監視局のキャッシュ.pkl> <two.pkl> <出力.pkl>"""
import sys, pickle, time
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.interpolate import RegularGridInterpolator as RI
import kanto_grid as K, kanto_front_line as FL, kanto_region_line_test as RT, kanto_region_mean_test as RM, kanto_edge_cut_line_test as EC, kanto_zero_wind_mean_line_test as ZW, kanto_two_line_test as TL


def cand(i, need=True):
    F, p, _ = RM.fields(i); T = p['T']; f = p['f']; g = lambda Z: np.gradient(Z, K.DY, K.DX); Ty, Tx = g(T); G = np.hypot(Tx, Ty); nx, ny = Tx / np.maximum(G, 1e-9), Ty / np.maximum(G, 1e-9); Gy, Gx = g(G); D = Gx * nx + Gy * ny; Dy, Dx = g(D); D2 = Dx * nx + Dy * ny
    X, Y, C2, GG = (RI(FL.AX, a, bounds_error=False) for a in (nx, ny, D2, G)); o = []
    for q in FL.contour(D, 0.0, FL.L_MIN, f):
        r = q[:, ::-1]; x, y = X(r), Y(r); d = np.gradient(q, axis=0); n = np.c_[-d[:, 1], d[:, 0]] / np.hypot(*d.T)[:, None]; s = n[:, 0] * x + n[:, 1] * y; n = n * np.sign(np.nansum(s)); s = abs(s); top = (np.nan_to_num(C2(r), nan=1) < 0) & (np.nan_to_num(s) > .5)
        for ty, e in (('南', TL.border(q, n, p['fv'].W, 0)), ('東', TL.border(q, n, p['fu'].W, 0))):
            on = top & np.isfinite(e) if need else top
            for a, b in FL.spans(FL.bridge(q, on)):
                if FL.length(q[a:b]) < FL.L_MIN: continue
                u, m = q[a:b], n[a:b]
                if (abs(m[:, 1]).mean() >= abs(m[:, 0]).mean()) != (ty == '南') or FL.behind(f, u, m): continue
                k = np.isfinite(e[a:b]); dd = np.interp(np.arange(b - a), np.flatnonzero(k), e[a:b][k]) if k.any() else np.zeros(b - a); u = np.c_[FL.along(u[:, 0], FL.SIG / FL.STEP), FL.along(u[:, 1], FL.SIG / FL.STEP)]; z = ZW.move(u, m, dd / 2); M = dict(ty=ty, d=dd, base=dict(xy=u, wn=m), xy=z, len=FL.length(u), G=float(np.nanmean(GG(u[:, ::-1]))) * 100); v, D_ = EC.crossed(i, z, M)[:2]
                if len(v) and (v / np.minimum(D_, 10) * 10).max().round(3) >= 5: o.append(M)
    return i, o


def pull(a):
    i, m = a; F, p, _ = RM.fields(i); u, wn = m['base']['xy'], m['base']['wn']; n = FL.normal(u, u, wn); Ty, Tx = np.gradient(p['T'], K.DY, K.DX); g = RI(FL.AX, np.hypot(Tx, Ty), bounds_error=False)((u[:, None] + TL.S[None, :, None] * n[:, None]).reshape(-1, 2)[:, ::-1]).reshape(len(u), -1)
    q = ZW.move(u, n, TL.S[np.nan_to_num(g, nan=-1).argmax(1)]); n = FL.normal(q, u, wn); e = TL.border(q, n, p['fv' if m['ty'] == '南' else 'fu'].W, 0); k = np.isfinite(e); d = np.interp(np.arange(len(q)), np.flatnonzero(k), e[k]) if k.any() else np.zeros(len(q)); return i, dict(ty=m['ty'], d=d, base=dict(xy=q, wn=n), xy=ZW.move(q, n, d / 2), cover=k.mean())


def six(o, v):
    r = b = g = 0
    for i in v:
        if i in o: r += 1 + (g if r else 0); g = 0
        else:
            g += 1
            if g > 1: r = 0
        b = max(b, r)
    return b >= 6


if __name__ == '__main__':
    HP, SPT, DD, AP, TW, OUT = sys.argv[1:7]; t0 = time.time(); RT.setup(HP, SPT, DD); _, RT.LW.AX, RT.AQ = pickle.load(open(AP, 'rb')); J, P0 = pickle.load(open(TW, 'rb')); N = P0['今の線']; I = sorted({i for v in J.values() for i in v}); w = lambda m: m['G'] * m['len']; o, rd = {}, {}
    with Pool(4) as pool: C = dict(pool.imap(cand, I, chunksize=16))
    for v in J.values():
        for a, b in FL.chain([[(w(m), m['xy']) for m in C[i]] for i in v]): o[v[a]] = C[v[a]][b]
    P = {'今の線': N, '等温線と0': P0['0・傾度'], '傾度の線と0': o, '傾度の線だけ': {i: dict(m, xy=m['base']['xy']) for i, m in o.items()}}
    with Pool(4) as pool: h = dict(pool.map(pull, list(P0['0・傾度'].items()), chunksize=16))
    print('寄せ版で 0 の線が ±20 km にある点', round(float(np.mean([m['cover'] for m in h.values()])), 2)); P['寄せた傾度の線と0'] = h; P['寄せた傾度の線だけ'] = {i: dict(m, xy=m['base']['xy']) for i, m in h.items()}; pickle.dump((J, P), open(OUT, 'wb')); I3 = set(I[::3])
    with Pool(4) as pool: Z = pool.map(TL.rate, [(i, k, m, N[i]['xy'] if i in N else None) for k, q in P.items() for i, m in q.items() if i in I3], chunksize=32)
    X = pd.DataFrame([dict(z, i=i, k=k) for i, k, z in Z]); com = set.intersection(*(set(X.i[X.k == k]) for k in P)); c = ['気温差', '風の差', '角度', '曲がり', '長さ', '差のない組', '離れ']
    for nm, Y in (('全部', X), (f'共通 {len(com)}', X[X.i.isin(com)])): print(nm); print(Y.groupby('k')[c].mean().loc[list(P)].round(2).to_string())
    for k, q in P.items(): print(k, '時刻%', round(100 * len(q) / len(I), 1), '6時間以上', sum(six(q, v) for v in J.values()), '1時間の動き', np.median([FL.away(q[i]['xy'], q[i + 1]['xy']) for i in q if i + 1 in q]).round(1))
    print(round(time.time() - t0), '秒')
