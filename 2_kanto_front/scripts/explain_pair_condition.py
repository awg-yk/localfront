"""条件①②の説明図(スライド用、2023-12-15 21時JST = No.266 の途中。explain_grid_panels.py と同じ時刻・同じ範囲)。
60地点の気温と、隣どうしの2地点(ドロネー、40 km 以内)の線。赤い太線 = 条件②に数える組(5 ℃以上で、暖かい側の地点だけに海からの風がある。kanto_pair_span.py)。同じ地点でつながった組だけ。紫 = 同じ条件だが、つながりから離れている組。破線 = その中で一番遠い2組の中点の間。銚子・館山の風を矢印で示す。背景は explain_station_pairs.py と同じ(海岸線と標高200 m)。
使い方: python3 explain_pair_condition.py <hourly.pkl> <地点.csv> <data> <viewer> <標高タイル> <出力png>"""
import sys, pickle
HP, SPT, D, VW, DEM, OUT = sys.argv[1:7]; sys.argv = ['x', '', '', '', '', 'D']
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
import kanto_grid as K, kanto_front_line as FL, kanto_profile_runs as PR, kanto_pair5_test as Q, kanto_pair_span as PS
from kanto_common import load_stations
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from kanto_dem import load_dem
plt.rcParams['font.family'] = 'IPAGothic'; t = pd.Timestamp('2023-12-15 21:00')
P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; g = lambda c: np.array([P[n][c].get(t, np.nan) for n in N], float); T, ws, wd = g('temp'), g('ws'), g('wd'); del P
xy = K.station_xy(S, N); A, B = np.triu_indices(len(N), 1); k = Q.pairs(xy); A, B = A[k], B[k]; d = np.hypot(*(xy[A] - xy[B]).T); v = np.full(len(A), np.nan); r = np.radians(wd); mask = K.make_mask(xy); VV, UU = np.where(ws == 0, 0, -ws * np.cos(r)), np.where(ws == 0, 0, -ws * np.sin(r)); _, hot, hh, cc = PS.warm_sea(T[None], VV[None], UU[None], A, B, d); hot = hot[0]; kk, sp, z, gg = PS.span(hot, xy, A, B); off = hot.copy(); off[kk[gg]] = False; hot = hot & ~off; LN = [] and FL.lines(*(K.interp(xy, z, mask) for z in (T, np.where(ws == 0, 0, -ws * np.cos(r)), np.where(ws == 0, 0, -ws * np.sin(r)))), pick=FL.picks(D)[t])
v = np.where(hot, np.abs(T[A] - T[B]) / np.minimum(d, 10) * 10, np.nan)
E, sea, px, py = load_dem(VW, DEM); X, Y = np.array([px(S[n][1]) for n in N]), np.array([py(S[n][0]) for n in N]); seg = lambda m: [[(X[i], Y[i]), (X[j], Y[j])] for i, j in zip(A[m], B[m])]; W = [pe.Stroke(linewidth=4, foreground='w'), pe.Normal()]
fig = plt.figure(figsize=(8.4, 8.6)); a = fig.add_axes([0, 0, 1, 1]); a.imshow(sea.astype(float), cmap=ListedColormap(['#F6F4EE', '#D3E4F2']), extent=(0, E.shape[1], E.shape[0], 0), interpolation='nearest')
a.add_collection(LineCollection(seg(~hot & ~off), colors='#9AA5B1', lw=1.4, zorder=2)); a.add_collection(LineCollection(seg(off), colors='#8E5BB5', lw=4.5, zorder=3)); a.add_collection(LineCollection(seg(hot), colors='#B9471A', lw=4.5, zorder=3)); [a.plot(px(m['xy'][:, 0] / K.KX + 140), py(m['xy'][:, 1] / K.KY + 36), color='k', lw=5, zorder=3.5, path_effects=[pe.Stroke(linewidth=8, foreground='w'), pe.Normal()]) for m in LN]; a.scatter(X, Y, c=T, cmap='RdYlBu_r', vmin=6, vmax=22, s=110, edgecolor='k', lw=.8, zorder=4)
for x, y, q in zip(X, Y, T): a.annotate(f'{q:.0f}', (x, y), xytext=(7, 5), textcoords='offset points', fontsize=14, zorder=6, path_effects=W)
for n, off, ha in (('銚子', (20, -88), 'right'), ('館山', (-52, -8), 'right')):
    i = [m.split('（')[0] for m in N].index(n); r = np.radians(wd[i]); u, w = -np.sin(r), -np.cos(r); L = .068 * (px(141.0) - px(138.85)); a.annotate('', xy=(X[i], Y[i]), xytext=(X[i] - u * L, Y[i] + w * L), arrowprops=dict(arrowstyle='-|>', color='#1F4E79', lw=4, mutation_scale=26, shrinkA=0, shrinkB=7), zorder=5); a.annotate(f'{n} {ws[i]:.1f} m/s', (X[i], Y[i]), xytext=off, textcoords='offset points', ha=ha, fontsize=18, color='#1F4E79', zorder=7, path_effects=W); print(n, ws[i], wd[i])
M = [((X[A[q]] + X[B[q]]) / 2, (Y[A[q]] + Y[B[q]]) / 2) for q in kk[list(z)]]; a.plot(*zip(*M), color='k', lw=3.5, ls=(0, (5, 3)), zorder=5, path_effects=[pe.Stroke(linewidth=6.5, foreground='w'), pe.Normal()]); a.scatter(*zip(*M), s=150, color='k', edgecolor='w', lw=2, zorder=6); a.annotate(f'{sp:.0f} km', (M[0][0] * .5 + M[1][0] * .5, M[0][1] * .5 + M[1][1] * .5), xytext=(9, 50), textcoords='offset points', ha='center', va='center', fontsize=24, zorder=8, bbox=dict(fc='w', ec='k', lw=1.5, pad=5))
a.set_xlim(px(138.85), px(141.0)); a.set_ylim(min(py(34.85), E.shape[0]), py(36.95)); a.set_axis_off(); a.set_aspect('equal'); fig.savefig(OUT, dpi=110, facecolor='white', bbox_inches='tight', pad_inches=0); j = np.nanargmax(v); print('広がり', round(sp, 1), '数える組', hot.sum(), '/', len(v), '最大', N[A[j]], N[B[j]], v[j].round(1), d[j].round(1))
