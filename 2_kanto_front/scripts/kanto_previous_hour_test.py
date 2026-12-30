"""試し(2026-12-30、ユーザーの質問「1時間前の気温と風で補間するほうが良いか」)。採用していない。
今の事例の線がある時刻で、地点を1/8ずつ抜いて残りから補間し、抜いた地点の値をどれだけ当てられるか(気温 ℃、風のベクトル m/s の誤差の大きさの平均)を比べる。抜いた地点は1時間前の値も使わない。
  今     = その時刻の値だけ(今の方法と同じ薄板スプライン)
  前同所 = 1時間前の値を同じ場所の観測として加える(2つの時刻の平均になる)
  前風   = 1時間前の値を、その地点の風で1時間流した場所の観測として加える
  前変化 = 1時間前の補間した場に、その間の変化(各地点の今 − 1時間前)を補間して足す
使い方: python3 kanto_previous_hour_test.py <hourly.pkl> <地点.csv> <viewer>"""
import sys, warnings; warnings.filterwarnings('ignore')
sys.argv = [sys.argv[0], *sys.argv[1:4], '-']
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.interpolate import RBFInterpolator
import kanto_grid as K, kanto_step_field_test as Q
from scipy.spatial import cKDTree
H1 = pd.Timedelta('1h'); FOLD = np.random.default_rng(0).permutation(len(Q.N)) % 8


def rb(x, v, q): return RBFInterpolator(x, v, kernel='thin_plate_spline', smoothing=K.SMOOTH)(q)


def one(a):
    ev, t, line = a; X1, X0 = (np.c_[A.sel(s)] .T if False else np.array(A.sel(s)).T for s in (t, t - H1)); xy = Q.xy; ok = np.isfinite(X1).all(1) & np.isfinite(X0).all(1); d = cKDTree(line).query(xy)[0]; o = []
    for k in range(8):
        i, j = np.flatnonzero(ok & (FOLD != k)), np.flatnonzero(ok & (FOLD == k))
        if not len(j): continue
        mv = xy[i] + X0[i][:, [2, 1]] * 3.6
        E = dict(今=rb(xy[i], X1[i], xy[j]), 前同所=rb(np.r_[xy[i], xy[i] + 1e-3], np.r_[X1[i], X0[i]], xy[j]), 前風=rb(np.r_[xy[i], mv + 1e-3], np.r_[X1[i], X0[i]], xy[j]), 前変化=rb(xy[i], X0[i], xy[j]) + rb(xy[i], X1[i] - X0[i], xy[j]))
        for m, z in enumerate(j): o.append((ev, d[z], *(x for e in E.values() for x in (abs(e[m, 0] - X1[z, 0]), np.hypot(*(e[m, 1:] - X1[z, 1:]))))))
    return o


if __name__ == '__main__':
    L = Q.lines_now()[::2]; T = {t for _, t, _ in L}; A = Q.Data(pd.DatetimeIndex(sorted(T | {t - H1 for t in T})))
    with Pool(4) as p: R = np.array([r for o in p.map(one, L, chunksize=20) for r in o])
    M = ('今', '前同所', '前風', '前変化'); print('時刻', len(L), '比べた値', len(R))
    for nm, q in (('全地点', R[:, 1] >= 0), ('線から20 km以内', R[:, 1] <= 20)): print(nm); print(pd.DataFrame(R[q][:, 2:].mean(0).reshape(4, 2), M, ['気温', '風']).round(3).to_string())
