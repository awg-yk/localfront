"""冬(12〜2月)の温度傾度 G(℃/100 km)の分布(全時刻・全格子)を求め、しきい値の候補(上位10%、5%、3%、1%)を出す。
対象: 2009/10〜2024/25 の16冬(59地点がそろう期間。那須烏山の観測開始が2009年2月のため)。
使い方: python3 kanto_grid_clim.py <hourly.pkl> <stations.csv> <出力md>
"""
import sys, pickle
import numpy as np, pandas as pd
import kanto_grid as K
from kanto_front_hourly import load_stations

A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2])
names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
T = pd.DataFrame({n: A[n].temp for n in names})
T = T[(T.index >= '2009-12-01 01:00') & (T.index <= '2025-03-01 00:00') & T.index.month.isin([12, 1, 2])]
bins = np.arange(0, 200.01, 0.1); hist = np.zeros(len(bins) - 1)
for t, row in T.iterrows():
    F = K.interp(xy, row.values, mask)
    G, *_ = K.gradients(F)
    g = G[np.isfinite(G)]
    hist += np.histogram(g, bins=bins)[0]
cdf = np.cumsum(hist) / hist.sum()
L = [f'# 冬の温度傾度の分布(2009/10〜2024/25の12〜2月、{len(T)}時間、格子{mask.sum()}点)', '',
     '| 上位 | G(℃/100 km) |', '|---|---|']
for p in (50, 90, 95, 97, 99):
    L.append(f'| {100-p}% | {bins[np.searchsorted(cdf, p / 100)]:.1f} |')
open(sys.argv[3], 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
