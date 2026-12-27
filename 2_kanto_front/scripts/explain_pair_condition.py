"""条件①②の説明図(スライド用、2023-12-15 21時JST = No.184 の途中。explain_grid_panels.py と同じ時刻・同じ範囲)。
60地点の気温と、隣どうしの2地点(ドロネー、40 km 以内)の線。黒 = 不連続線。不連続線をはさみ、気温差(暖気側 − 寒気側)が 5 ℃以上の組を赤い太線で示す(10 km より近い組だけ ℃/10 km)。銚子・館山の風を矢印で示す。背景は explain_station_pairs.py と同じ(海岸線と標高200 m)。
使い方: python3 explain_pair_condition.py <hourly.pkl> <地点.csv> <data> <viewer> <標高タイル> <出力png>"""
import sys, pickle
HP, SPT, D, VW, DEM, OUT = sys.argv[1:7]; sys.argv = ['x', '', '', '', '', 'D']
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
import kanto_grid as K, kanto_front_line as FL, kanto_profile_runs as PR, kanto_pair5_test as Q
from kanto_common import load_stations
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from kanto_dem import load_dem
plt.rcParams['font.family'] = 'IPAGothic'; t = pd.Timestamp('2023-12-15 21:00')
P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; g = lambda c: np.array([P[n][c].get(t, np.nan) for n in N], float); T, ws, wd = g('temp'), g('ws'), g('wd'); del P
xy = K.station_xy(S, N); A, B = np.triu_indices(len(N), 1); k = Q.pairs(xy); A, B = A[k], B[k]; d = np.hypot(*(xy[A] - xy[B]).T); v = np.full(len(A), np.nan); r = np.radians(wd); mask = K.make_mask(xy); LN = FL.lines(*(K.interp(xy, z, mask) for z in (T, np.where(ws == 0, 0, -ws * np.cos(r)), np.where(ws == 0, 0, -ws * np.sin(r)))), [PR.threshold(D)], 50)
for m in LN:   # 線をはさむ組(kanto_pair5_test.one と同じ)
    q, n = m['xy'], m['wn']; j = np.hypot(xy[:, None, 0] - q[None, :, 0], xy[:, None, 1] - q[None, :, 1]).argmin(1); s = np.sign(((xy - q[j]) * n[j]).sum(1)); s[(j < 2) | (j > len(q) - 3) | ~np.isfinite(T)] = 0; h = s[A] * s[B] < 0; v[h] = ((T[A] - T[B]) * s[A] / np.minimum(d, 10) * 10)[h]
hot = np.nan_to_num(v).round(3) >= 5
E, sea, px, py = load_dem(VW, DEM); X, Y = np.array([px(S[n][1]) for n in N]), np.array([py(S[n][0]) for n in N]); seg = lambda m: [[(X[i], Y[i]), (X[j], Y[j])] for i, j in zip(A[m], B[m])]; W = [pe.Stroke(linewidth=4, foreground='w'), pe.Normal()]
fig = plt.figure(figsize=(8.4, 8.6)); a = fig.add_axes([0, 0, 1, 1]); a.imshow(sea.astype(float), cmap=ListedColormap(['#F6F4EE', '#D3E4F2']), extent=(0, E.shape[1], E.shape[0], 0), interpolation='nearest')
a.add_collection(LineCollection(seg(~hot), colors='#9AA5B1', lw=1.4, zorder=2)); a.add_collection(LineCollection(seg(hot), colors='#B9471A', lw=4.5, zorder=3)); [a.plot(px(m['xy'][:, 0] / K.KX + 140), py(m['xy'][:, 1] / K.KY + 36), color='k', lw=5, zorder=3.5, path_effects=[pe.Stroke(linewidth=8, foreground='w'), pe.Normal()]) for m in LN]; a.scatter(X, Y, c=T, cmap='RdYlBu_r', vmin=6, vmax=22, s=110, edgecolor='k', lw=.8, zorder=4)
for x, y, z in zip(X, Y, T): a.annotate(f'{z:.0f}', (x, y), xytext=(7, 5), textcoords='offset points', fontsize=14, zorder=6, path_effects=W)
for n, off, ha in (('銚子', (20, -88), 'right'), ('館山', (-52, -8), 'right')):
    i = [m.split('（')[0] for m in N].index(n); r = np.radians(wd[i]); u, w = -np.sin(r), -np.cos(r); L = .068 * (px(141.0) - px(138.85)); a.annotate('', xy=(X[i], Y[i]), xytext=(X[i] - u * L, Y[i] + w * L), arrowprops=dict(arrowstyle='-|>', color='#1F4E79', lw=4, mutation_scale=26, shrinkA=0, shrinkB=7), zorder=5); a.annotate(f'{n} {ws[i]:.1f} m/s', (X[i], Y[i]), xytext=off, textcoords='offset points', ha=ha, fontsize=18, color='#1F4E79', zorder=7, path_effects=W); print(n, ws[i], wd[i])
a.set_xlim(px(138.85), px(141.0)); a.set_ylim(min(py(34.85), E.shape[0]), py(36.95)); a.set_axis_off(); a.set_aspect('equal'); fig.savefig(OUT, dpi=110, facecolor='white', bbox_inches='tight', pad_inches=0); j = np.nanargmax(v); print('はさむ組', np.isfinite(v).sum(), '5 ℃以上', hot.sum(), '/', len(v), '最大', N[A[j]], N[B[j]], v[j].round(1), d[j].round(1))
