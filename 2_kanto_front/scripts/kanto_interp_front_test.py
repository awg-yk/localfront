"""試し(2026-12-30、ユーザーの質問「薄板スプラインは、局地前線のような不連続には不向きではないか」)。
A 今の事例の線がある時刻(1つおき)で、地点を1/8ずつ抜き、残りから抜いた地点の気温と風を当てる誤差を、今の線からの距離ごとに比べる。
B 人工の前線(explain_interp_wind.py。幅5 km、5/15 ℃)で、気温の行き過ぎ(5 ℃より低い・15 ℃より高い値)、変わり目の幅、傾きが最大の位置のずれを比べる(ならしなし)。
使い方: python3 kanto_interp_front_test.py <hourly.pkl> <地点.csv> <viewer>"""
import sys, warnings; warnings.filterwarnings('ignore')
sys.argv = [sys.argv[0], *sys.argv[1:4], '-']
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.interpolate import RBFInterpolator, LinearNDInterpolator
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_step_field_test as Q
FOLD = np.random.default_rng(0).permutation(len(Q.N)) % 8


def rbf(k, s): return lambda x, v, q: RBFInterpolator(x, v, kernel=k, smoothing=s)(q)
def near(x, v, q): return v[cKDTree(x).query(q)[1]]


def tri(x, v, q):
    o = LinearNDInterpolator(x, v)(q); b = ~np.isfinite(o).all(1); o[b] = near(x, v, q[b]) if b.any() else o[b]; return o


def barnes(x, v, q, k=20., g=.3):   # 2-pass。影響の幅 k km、2回目は幅の2乗を g 倍
    W = lambda a, b, c: (lambda w: w / w.sum(1, keepdims=True))(np.exp(-((a[:, None] - b[None]) ** 2).sum(2) / c) + 1e-30); return W(q, x, k * k) @ v + W(q, x, g * k * k) @ (v - W(x, x, k * k) @ v)


def split(x, v, q):
    """暖気と寒気の2つに分け(k-means)、それぞれの中だけで補間する(境目で不連続になる)。どちらに入るかは、所属(0/1)を補間した値が 0.5 以上か"""
    g, ok = Q.groups(*(v.T if v.shape[1] == 3 else (v[:, 0], v[:, 0] * 0 + np.arange(len(v)) * 1e-9, v[:, 0] * 0 + np.arange(len(v)) * 1e-9))); w = rbf('thin_plate_spline', K.SMOOTH)(x, g[:, None].astype(float), q)[:, 0] >= .5; o = np.empty((len(q), v.shape[1]))
    for c in (False, True):
        m = w == c
        if m.any(): o[m] = (rbf('thin_plate_spline', K.SMOOTH) if (g == c).sum() >= 6 else near)(x[g == c], v[g == c], q[m])
    return o


M = {'薄板スプライン(今)': rbf('thin_plate_spline', K.SMOOTH), '薄板スプライン(ならしなし)': rbf('thin_plate_spline', 0), 'かどのある補間(距離に比例)': rbf('linear', 0), '三角形の直線補間': tri, '一番近い地点(矩形)': near, '2-pass Barnes': barnes, '暖気と寒気を別々に補間': split}


def one(a):
    _, t, line = a; X = np.array(A.sel(t)).T; ok = np.isfinite(X).all(1); d = cKDTree(line).query(Q.xy)[0]; o = []
    for k in range(8):
        i, j = np.flatnonzero(ok & (FOLD != k)), np.flatnonzero(ok & (FOLD == k))
        if len(j): E = [f(Q.xy[i], X[i], Q.xy[j]) - X[j] for f in M.values()]; o += [(d[z], *(x for e in E for x in (abs(e[m, 0]), np.hypot(*e[m, 1:])))) for m, z in enumerate(j)]
    return o


def synth(y0):
    st = lambda y: 10 - 5 * np.tanh((y - y0) / (2.5 / np.arctanh(.8))); v = st(Q.xy[:, 1])[:, None]; y = np.arange(y0 - 40, y0 + 40.1, .5); o = []
    for f in M.values():
        r = []
        for x in np.arange(-45, 26, 10.): z = f(Q.xy, v, np.c_[np.full(len(y), x), y])[:, 0]; g = -np.gradient(z, y); hit = lambda a: y[np.flatnonzero(z > a)[-1]] if (z > a).any() else np.nan; r.append((max(z.max() - 15, 5 - z.min(), 0), abs(y[np.argmax(np.convolve(g, np.ones(9) / 9, 'same'))] - y0), hit(6) - hit(14)))
        o.append(r)
    return o


if __name__ == '__main__':
    L = Q.lines_now()[::2]; A = Q.Data(pd.DatetimeIndex(sorted({t for _, t, _ in L})))
    with Pool(4) as p: R = np.array([r for o in p.imap(one, L, chunksize=10) for r in o]); B = np.array(p.map(synth, np.arange(-40, -14, 2.)))
    n = list(M); print('A 時刻', len(L)); o = {}
    for nm, a, b in (('0〜10 km', 0, 10), ('10〜20 km', 10, 20), ('20 km〜', 20, 999)): q = R[(R[:, 0] >= a) & (R[:, 0] < b), 1:].mean(0).reshape(len(n), 2); o[nm + ' 気温'], o[nm + ' 風'] = q.T; print(nm, ((R[:, 0] >= a) & (R[:, 0] < b)).sum())
    print(pd.DataFrame(o, n).round(2).to_string()); B = B.transpose(1, 0, 2, 3).reshape(len(n), -1, 3); print('B'); print(pd.DataFrame(np.c_[np.nanmedian(B[:, :, 0], 1), np.nanpercentile(B[:, :, 0], 90, 1), np.nanmedian(B[:, :, 1], 1), np.nanpercentile(B[:, :, 1], 90, 1), np.nanmedian(B[:, :, 2], 1)], n, ['行き過ぎ中央', '90%', '位置のずれ中央', '90%', '幅']).round(1).to_string())
