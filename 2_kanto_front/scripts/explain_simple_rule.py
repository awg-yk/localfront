"""観測値だけの単純な条件(5 ℃以上で風も不連続な、隣どうしの組が3組以上)の図(2027-01-01)。赤 = 数える組、灰 = 5 ℃以上だが風の条件に合わない組、数字 = 気温、矢印 = 風
使い方: python3 explain_simple_rule.py <hourly.pkl> <地点.csv> <viewer> <標高タイル> <出力png> <時刻> <時刻>"""
import sys, pickle
HP, SPT, VW, DEM, OUT, TS = *sys.argv[1:6], sys.argv[6:]; sys.argv = ['x'] + [''] * 6
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.colors import ListedColormap
import kanto_wind_break_test as X, kanto_grid as K
from kanto_common import load_stations
from kanto_dem import load_dem
plt.rcParams['font.family'] = 'IPAGothic'; P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; h = pd.DatetimeIndex(TS)
W = X.Net(*[np.array([P[n][~P[n].index.duplicated()][k].reindex(h).values for n in N], float).T for k in ('temp', 'ws', 'wd')], np.asarray(K.station_xy(S, N), float)); E, sea, px, py = load_dem(VW, DEM); x, y = np.array([px(S[n][1]) for n in N]), np.array([py(S[n][0]) for n in N])
fig, ax = plt.subplots(1, 2, figsize=(11, 6.9))
for i, (a, t) in enumerate(zip(ax, h)):
    al = W.masks(i, '片境1')[0]; k = W.v[i] & al; a.imshow(sea.astype(float), cmap=ListedColormap(['#F6F4EE', '#D3E4F2']), extent=(0, E.shape[1], E.shape[0], 0), interpolation='nearest')
    for q in np.flatnonzero(W.v[i]): a.plot(x[[W.A[q], W.B[q]]], y[[W.A[q], W.B[q]]], color='#C8102E' if k[q] else '#9AA0A8', lw=5, zorder=3, solid_capstyle='round')
    a.scatter(x, y, c=W.T[i], cmap='RdYlBu_r', s=45, edgecolor='k', lw=.6, zorder=5); a.quiver(x, y, W.U[i], W.V[i], scale=70, width=.005, color='#1F4E9E', zorder=5.5)
    for u, v, z in zip(x, y, W.T[i]):
        if z == z: a.annotate(f'{z:.0f}', (u, v), xytext=(5, 4), textcoords='offset points', fontsize=10, zorder=6, path_effects=[pe.Stroke(linewidth=3, foreground='w'), pe.Normal()])
    a.set_title(f'{t:%Y-%m-%d %H}時: {k.sum()}組 → {"満たす" if k.sum() >= 3 else "満たさない"}', fontsize=17); a.set_xlim(px(138.85), px(141.0)); a.set_ylim(min(py(34.85), E.shape[0]), py(36.95)); a.set_axis_off(); a.set_aspect('equal')
fig.subplots_adjust(0, .06, 1, .94, .02); [fig.text(u, .018, s, color=c, fontsize=14, ha='center') for u, s, c in ((.27, '赤: 数える組(5 ℃以上で、風も不連続)', '#C8102E'), (.76, '灰: 5 ℃以上でも、風が不連続ではない組', '#6b7078'))]; fig.savefig(OUT, dpi=110, facecolor='w')
