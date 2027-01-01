"""条件②に風の不連続を入れる案(片境1)の図(2027-01-01)。上段 = 満たす例、下段 = 気温差と海からの風だけなら満たすが、風の不連続がなくて外れる例
赤 = 気温差5 ℃以上で風の不連続もある組、桃 = つなぐ組(2〜5 ℃、風の不連続あり)、灰 = 気温差は5 ℃以上だが風の不連続がない(または、つながらない)組、黒 = 不連続線の候補(②とは別に計算)、矢印 = 風
使い方: python3 explain_wind_break.py <hourly.pkl> <地点.csv> <C.pkl> <viewer> <標高タイル> <出力png> <時刻> …"""
import sys, pickle
HP, SPT, CP, VW, DEM, OUT, TS = *sys.argv[1:7], sys.argv[7:]; sys.argv = ['x'] + [''] * 6
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.colors import ListedColormap
import kanto_wind_break_test as X, kanto_grid as K
from kanto_common import load_stations
from kanto_dem import load_dem
from kanto_profile_runs import flags
plt.rcParams['font.family'] = 'IPAGothic'; M = '片境1'; P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; C = pickle.load(open(CP, 'rb')); H = flags('../data').index; h = pd.DatetimeIndex(TS)
W = X.Net(*[np.array([P[n][~P[n].index.duplicated()][k].reindex(h).values for n in N], float).T for k in ('temp', 'ws', 'wd')], np.asarray(K.station_xy(S, N), float)); E, sea, px, py = load_dem(VW, DEM); x, y = np.array([px(S[n][1]) for n in N]), np.array([py(S[n][0]) for n in N]); wh = [pe.Stroke(linewidth=3, foreground='w'), pe.Normal()]
fig, ax = plt.subplots(2, 2, figsize=(11, 12.8))
for i, (a, t) in enumerate(zip(ax.flat, h)):
    al, _ = W.masks(i, M); s1, q1 = W.rule(i, M); s0, _ = W.rule(i, '片側'); a.imshow(sea.astype(float), cmap=ListedColormap(['#F6F4EE', '#D3E4F2']), extent=(0, E.shape[1], E.shape[0], 0), interpolation='nearest')
    for q in range(len(W.A)):
        five = W.v[i][q]
        if not five and not (al[q] and W.q[i][q] >= 2): continue
        a.plot(x[[W.A[q], W.B[q]]], y[[W.A[q], W.B[q]]], color='#C8102E' if five and q in q1 and al[q] else '#9AA0A8' if five else '#F0A3AE', lw=5 if five else 2.6, zorder=3 if five else 2.5, solid_capstyle='round')
    L = C[H.get_loc(t)]
    if L: L = np.asarray(max(L, key=lambda z: z['w'])['q'], float); a.plot(px(L[:, 0] / K.KX + 140), py(L[:, 1] / K.KY + 36), color='k', lw=3, zorder=4, path_effects=[pe.Stroke(linewidth=5.5, foreground='w'), pe.Normal()])
    a.scatter(x, y, c=W.T[i], cmap='RdYlBu_r', s=45, edgecolor='k', lw=.6, zorder=5); a.quiver(x, y, W.U[i], W.V[i], scale=70, width=.005, color='#1F4E9E', zorder=5.5)
    for u, v, z in zip(x, y, W.T[i]):
        if z == z: a.annotate(f'{z:.0f}', (u, v), xytext=(5, 4), textcoords='offset points', fontsize=10, zorder=6, path_effects=wh)
    a.set_title(f'{t:%Y-%m-%d %H}時  風の不連続なし {s0:.0f} km → あり {max(s1, 0) if s1 == s1 else 0:.0f} km', fontsize=14); a.set_xlim(px(138.85), px(141.0)); a.set_ylim(min(py(34.85), E.shape[0]), py(36.95)); a.set_axis_off(); a.set_aspect('equal')
fig.subplots_adjust(0, .04, 1, .97, .02, .05); [fig.text(u, .012, s, color=c, fontsize=13, ha='center') for u, s, c in ((.18, '赤: 5 ℃以上で風も不連続', '#C8102E'), (.47, '桃: つなぐ組(2〜5 ℃)', '#C25A6A'), (.73, '灰: 条件に入らない5 ℃以上', '#6b7078'), (.93, '黒: 不連続線', 'k'))]; fig.savefig(OUT, dpi=100, facecolor='w')
