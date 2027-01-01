"""②の案(kanto_pair_wind_select.py)で、暖かい側の地点が1地点だけの時刻と、2地点以上の時刻の例。赤 = 5 ℃以上で、暖かい側の地点だけに海からの風がある組。大きい丸 = その暖かい側の地点。黒 = 不連続線(長さの下限なしで引いたもの)。
使い方: python3 explain_warm_stations.py <hourly.pkl> <地点.csv> <viewer> <標高タイル> <kanto_pair_wind_select.py の出力.pkl> <出力png> <時刻1> <時刻2>"""
import sys, pickle
HP, SPT, VW, DEM, SEL, OUT = sys.argv[1:7]; TS = [pd_ for pd_ in sys.argv[7:9]]
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.colors import ListedColormap
import kanto_grid as K
from kanto_common import load_stations
from kanto_dem import load_dem
plt.rcParams['font.family'] = 'IPAGothic'; P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; _, L, PP, Z = pickle.load(open(SEL, 'rb')); E, sea, px, py = load_dem(VW, DEM); X, Y = np.array([px(S[n][1]) for n in N]), np.array([py(S[n][0]) for n in N]); W = [pe.Stroke(linewidth=3.5, foreground='w'), pe.Normal()]
fig, ax = plt.subplots(1, 2, figsize=(15, 8.1)); fig.subplots_adjust(0, 0, 1, .93, .02)
for a, ts in zip(ax, TS):
    t = pd.Timestamp(ts); g = lambda c: np.array([P[n][c].get(t, np.nan) for n in N], float); T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); q = PP[L.index.get_loc(t)]; warm = {p[0] for p in q}; print(t, q, 'L', L.len[t])
    a.imshow(sea.astype(float), cmap=ListedColormap(['#F6F4EE', '#D3E4F2']), extent=(0, E.shape[1], E.shape[0], 0), interpolation='nearest')
    for h, c in q: i, j = N.index(h), N.index(c); a.plot(X[[i, j]], Y[[i, j]], color='#B9471A', lw=4.5, zorder=3)
    if t in Z: m = Z[t]; a.plot(px(m[:, 0] / K.KX + 140), py(m[:, 1] / K.KY + 36), color='k', lw=4, zorder=3.5, path_effects=[pe.Stroke(linewidth=7, foreground='w'), pe.Normal()])
    a.barbs(X, Y, -ws * np.sin(wd), -ws * np.cos(wd), length=6.5, color='#1F4E79', lw=1, barb_increments=dict(half=1, full=2, flag=10), zorder=3.8); a.scatter(X, Y, c=T, cmap='RdYlBu_r', vmin=np.nanmin(T), vmax=np.nanmax(T), s=[190 if n in warm else 50 for n in N], edgecolor='k', lw=[2.4 if n in warm else .7 for n in N], zorder=4)
    for x, y, z, n in zip(X, Y, T, N): u = any(n in p for p in q); few = len(q) <= 3; a.annotate(f'{n} {z:.1f}' if u and few else f'{z:.0f}', (x, y), xytext=(8, -16 if n in warm and not few else 7), textcoords='offset points', fontsize=15 if u else 10.5, zorder=6, path_effects=W)
    a.set_xlim(px(138.9), px(141.0)); a.set_ylim(min(py(34.85), E.shape[0]), py(36.9)); a.set_axis_off(); a.set_aspect('equal'); a.set_title(f'{t:%Y-%m-%d %H}時  暖かい側 {len(warm)}地点', fontsize=21)
fig.savefig(OUT, dpi=110, facecolor='white')
