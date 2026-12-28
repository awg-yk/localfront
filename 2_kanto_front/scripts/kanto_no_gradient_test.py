"""試し(2026-12-28、ユーザーの質問「温度傾度 上位20% の条件は必要か」): ③の温度傾度のしきい値(13.0 ℃/100 km)をなくして、海からの風(①)のある全時刻で線を引き直す。
出力: <出力>.pkl(線ごと: t、g 0=今 1=しきい値なし、len、G 温度傾度の平均、lat、lon、c はさむ組の気温差の最大、xy)。検出の条件は変えていない。
使い方: python3 kanto_no_gradient_test.py <hourly.pkl> <地点.csv> <data> <出力.pkl>"""
import sys; A_ = sys.argv[1:]; sys.argv = ['x'] * 5 + ['D']
import pickle, numpy as np, pandas as pd
from multiprocessing import Pool
import kanto_grid as K, kanto_front_line as FL, kanto_profile_runs as PR, kanto_pair5_test as Q
from kanto_common import load_stations
P = pickle.load(open(A_[0], 'rb')); S = load_stations(A_[1]); N = [n for n in S if n in P]; f = PR.flags(A_[2]); W = f.index[(f.sea_cho | f.sea_tat).values]
Z = {k: np.array([P[n][k][~P[n].index.duplicated()].reindex(W).values for n in N]).astype(float) for k in ('temp', 'ws', 'wd')}; del P
xy = K.station_xy(S, N); M = K.make_mask(xy); TH = PR.threshold(A_[2]); A, B = np.triu_indices(len(N), 1); k = Q.pairs(xy); A, B = A[k], B[k]; DS = np.hypot(*(xy[A] - xy[B]).T)


def one(i):
    T, ws, wd = (Z[k][:, i] for k in ('temp', 'ws', 'wd')); r = np.radians(wd); v, u = np.where(ws == 0, 0, -ws * np.cos(r)), np.where(ws == 0, 0, -ws * np.sin(r)); o = []
    for m in FL.lines(*(K.interp(xy, z, M) for z in (T, v, u)), [TH, 0.0], 50):
        s = Q.sides(xy, A, B, m); c = (T[A] - T[B]) * s / np.minimum(DS, 10) * 10; c = c[(s != 0) & np.isfinite(c)]; o.append((W[i], m['k'], m['len'], m['G'], m['lat'], m['lon'], float(c.max()) if len(c) else np.nan, np.float32(m['xy'])))
    return o


if __name__ == '__main__':
    with Pool(4) as p: R = p.map(one, range(len(W)), chunksize=40)
    L = pd.DataFrame([x for o in R for x in o], columns='t g len G lat lon c xy'.split()); L.to_pickle(A_[3]); print(len(W), L.groupby('g').t.nunique().to_dict())
