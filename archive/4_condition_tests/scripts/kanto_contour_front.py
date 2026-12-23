"""試し(2026-12-23 ユーザーの提案「等値線に沿った形に」): 海からの風の成分の等値線そのものを前線ラインにする。
  南の型 = 南風成分、東の型 = 東風成分の等値線(LEV m/s)のうち、線の上の温度傾度がしきい値以上で、風の強い側が暖かい部分(∇T·∇W > 0)が続くところ。
  暖気側15 km の風は使わない。20 km 以上の部分を、型・風の値・温度傾度のしきい値(上位20・30・40%)ごとに書き出す。
使い方: PYTHONPATH=. python3 kanto_contour_front.py <hourly.pkl> <stations.csv> <data> <出力 csv.gz> [分割 k/n]"""
import sys, pickle
import numpy as np, pandas as pd, contourpy
from multiprocessing import Pool
from scipy.interpolate import RegularGridInterpolator as RI
import kanto_grid as K
from kanto_common import load_stations
LEV = (.5, 1., 1.5, 2.)


def resample(p, h):
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; q = np.linspace(0, s[-1], max(int(round(s[-1] / h)), 1) + 1)
    return np.c_[np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])]


def bend(p):
    q = np.diff(resample(p, 10), axis=0); a = np.degrees(np.arctan2(q[:, 1], q[:, 0])); return np.abs((np.diff(a) + 180) % 360 - 180).sum() / max(np.hypot(*q.T).sum(), 1) * 100


def lines_of(F, W, thr, levs=LEV, lmin=20):
    """気温 F と風の成分 W の格子から、線のリスト(dict: lev, pct, xy(2.5 km ごと), len, G, nx, ny)"""
    G, _, nx, ny = K.gradients(F); wy, wx = np.gradient(W, K.DY, K.DX); f = lambda a: RI((K.GY[:, 0], K.GX[0]), a, bounds_error=False); g, a, b, c, d = f(G), f(nx), f(ny), f(wx), f(wy); cg = contourpy.contour_generator(K.GX[0], K.GY[:, 0], np.ma.masked_invalid(W)); o = []
    for v in levs:
        for p in cg.lines(v):
            if np.hypot(*np.diff(p, axis=0).T).sum() < lmin: continue
            q = resample(p, 2.5); r = q[:, ::-1]; gg, x, y = g(r), a(r), b(r); up = x * c(r) + y * d(r) > 0
            for pct, th in thr.items():
                on = up & (gg >= th); e = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
                for i, j in zip(e[::2], e[1::2]):
                    L = np.hypot(*np.diff(q[i:j], axis=0).T).sum() if j - i > 1 else 0
                    if L >= lmin: o.append(dict(lev=v, pct=pct, xy=q[i:j], len=L, G=gg[i:j].mean(), nx=x[i:j].mean(), ny=y[i:j].mean()))
    return o


def one(t):
    v = lambda k: np.array([A[n][k].get(t, np.nan) for n in names]); ws, wd = v('ws'), np.radians(v('wd')); V, U = -ws * np.cos(wd), -ws * np.sin(wd); V[ws == 0] = U[ws == 0] = 0
    F = K.interp(xy, v('temp'), mask); o = []
    if np.isnan(F).all(): return o
    for ty, W in (('南', V), ('東', -U)):
        for r in lines_of(F, K.interp(xy, W, mask), THR):
            p = r['xy']; la, lo = p[:, 1] / K.KY + 36, p[:, 0] / K.KX + 140
            o.append((t, ty, r['lev'], r['pct'], round(r['len'], 1), round(r['G'], 1), round(r['nx'], 2), round(r['ny'], 2), round(bend(p)), round(((la < 35.55) & (lo > 139.8)).mean(), 2), round(la.mean(), 3), round(lo.mean(), 3)))
    return o


if __name__ == '__main__':
    from kanto_profile_runs import flags, threshold
    A = pickle.load(open(sys.argv[1], 'rb')); S_ = load_stations(sys.argv[2]); names = [n for n in S_ if n in A]; xy = K.station_xy(S_, names); mask = K.make_mask(xy); THR = {p: threshold(sys.argv[3], p) for p in (20, 30, 40)}
if __name__ == '__main__':
    from kanto_profile_events import shape_ok
    f = flags(sys.argv[3]); H = list(f.index[shape_ok(f, '東').values])
    if len(sys.argv) > 5: H = H[::int(sys.argv[5])]
    with Pool(4) as p: R = pd.DataFrame([r for o in p.imap(one, H, chunksize=50) for r in o], columns='t ty lev pct len G nx ny bend boso lat lon'.split())
    R.to_csv(sys.argv[4], index=False); print('しきい値', THR, '時刻', len(H), '線', len(R))
