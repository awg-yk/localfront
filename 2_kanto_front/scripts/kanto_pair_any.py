"""【今の条件では使わない。2026-12-27 に、気温差は不連続線をはさむ組だけで見ることにした】気温差の毎時の値: 関東のどこかの隣どうしの2地点(ドロネー三角形分割の辺で 40 km 以内。10 km より近い組だけ ℃/10 km)の気温差の、一番大きい値。前線の線は使わない。
出力: <data>/pair5_any.csv.gz(t, dt。切り捨てずに小数3桁)
使い方: python3 kanto_pair_any.py <hourly.pkl> <地点.csv> <data>"""
import sys, pickle
HP, SPT, D = sys.argv[1:4]; sys.argv = ['x', '', '', '', '', 'D']
import numpy as np, pandas as pd
import kanto_grid as K, kanto_profile_runs as PR, kanto_pair5_test as Q
from kanto_common import load_stations
I = PR.flags(D).index; P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = K.station_xy(S, N); T = np.array([P[n].temp[~P[n].index.duplicated()].reindex(I).values for n in N], float).T; A, B = np.triu_indices(len(N), 1); k = Q.pairs(xy); A, B = A[k], B[k]
V = np.abs(T[:, A] - T[:, B]) / np.minimum(np.hypot(*(xy[A] - xy[B]).T), 10) * 10; m = pd.Series(np.nan_to_num(V, nan=-1).max(1).round(3), I); m[m < 0] = np.nan
pd.DataFrame(dict(t=I, dt=m.values)).to_csv(f'{D}/pair5_any.csv.gz', index=False); print(len(m), '5 ℃以上', int((m >= 5).sum()))
