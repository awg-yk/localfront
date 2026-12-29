"""前線形成関数で引く今の線と、「温度傾度の極大の線」(2026-12-29、ユーザーの案)の見比べの図。採用はしていない。
温度傾度の極大の線 = ならした気温(10 km)の温度傾度が、線を横切る向きに極大になる所をつないだ線。上位20%(13.0 ℃/100 km)以上が50 km以上(20 kmまでの途切れは可)続き、5 ℃以上の組を2つ以上通るもののうち、温度傾度の合計が一番大きい1本。風は使わない。
使い方: python3 explain_gradient_line.py <hourly.pkl> <地点.csv> <data> <viewer> <標高タイル> <出力.png>"""
import sys, pickle
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from kanto_common import load_stations
from kanto_dem import load_dem
import kanto_grid as K, kanto_front_line as FL, kanto_strong_lines as SL
HP, SPT, D, VW, DEM, OUT = sys.argv[1:7]; plt.rcParams.update({'font.family': 'IPAPGothic', 'font.size': 14}); CUR, NEW = '#191919', '#c2410c'
PAN = [('2023-12-15 21:00', '多くの時刻: ほぼ同じ所を通る')] + [tuple(a.split('|')) for a in sys.argv[7:]]
P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; IX = pd.DatetimeIndex([t for t, _ in PAN]); g = lambda c: np.array([P[n][c][~P[n].index.duplicated()].reindex(IX).values for n in N], float).T; T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); del P
V, U = np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd)); xy = K.station_xy(S, N); mask = K.make_mask(xy); A, B = np.triu_indices(len(N), 1); k = SL.neighbours(xy); A, B = A[k], B[k]; DS = np.hypot(*(xy[A] - xy[B]).T); E, sea, px, py = load_dem(VW, DEM); X, Y = np.array([px(S[n][1]) for n in N]), np.array([py(S[n][0]) for n in N]); PK = FL.picks(D); lo = lambda q: (px(q[:, 0] / K.KX + 140), py(q[:, 1] / K.KY + 36))


def ridge(G, T_):
    """温度傾度の極大の線(1本。なければ None)"""
    p = FL.prepare(*G); Ty, Tx = np.gradient(p['T'], K.DY, K.DX); s = np.hypot(Tx, Ty); gy, gx = np.gradient(s, K.DY, K.DX); f0, is0 = FL.FMIN, FL.is_line; FL.FMIN, FL.is_line = -1e9, lambda r: True
    try: L = FL.trace(p, -(gx * Tx + gy * Ty) / np.maximum(s, 1e-6), 13.0, 50, '南東', True)
    finally: FL.FMIN, FL.is_line = f0, is0
    n5 = lambda m: (np.nan_to_num((T_[A] - T_[B]) * SL.sides(xy, A, B, m) / np.minimum(DS, 10) * 10).round(3) >= SL.T_MIN).sum(); return max((m for m in L if n5(m) >= 2), key=lambda m: m['G'] * m['len'], default=None)


fig, ax = plt.subplots(2, 2, figsize=(13.2, 15)); fig.subplots_adjust(left=.01, right=.99, top=.875, bottom=.01, wspace=.02, hspace=.075)
for a, i in zip(ax.flat, range(len(PAN))):
    G = [K.interp(xy, z[i], mask) for z in (T, V, U)]; c = FL.lines(*G, 0.0, pick=PK[IX[i]]) if IX[i] in PK else []; r = ridge(G, T[i]); d = np.abs(T[i][A] - T[i][B]) / np.minimum(DS, 10) * 10; hot = np.nan_to_num(d).round(3) >= SL.T_MIN
    a.imshow(sea.astype(float), cmap=ListedColormap(['#F6F4EE', '#DDE9F4']), extent=(0, E.shape[1], E.shape[0], 0), interpolation='nearest'); a.add_collection(LineCollection([[(X[u], Y[u]), (X[v], Y[v])] for u, v in zip(A[hot], B[hot])], colors='#7fb2ec', lw=2.6, zorder=2))
    for q, col, w in ([(m['xy'], CUR, 4.5) for m in c] + ([(r['xy'], NEW, 4.5)] if r else [])): a.plot(*lo(q), color=col, lw=w, zorder=4, path_effects=[pe.Stroke(linewidth=w + 3, foreground='w'), pe.Normal()])
    a.quiver(X, Y, U[i], V[i], color='#1F4E79', scale=130, width=.0042, zorder=5)
    for x, y, z in zip(X, Y, T[i]):
        if np.isfinite(z): a.annotate(f'{z:.0f}', (x, y), xytext=(3, -13), textcoords='offset points', fontsize=11, color='#444', zorder=6, path_effects=[pe.Stroke(linewidth=2.5, foreground='w'), pe.Normal()])
    a.set_xlim(px(138.75), px(141.0)); a.set_ylim(min(py(34.85), E.shape[0]), py(36.85)); a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]; a.set_title(f'{PAN[i][1]}\n{IX[i]:%Y-%m-%d %H時}', loc='left', fontsize=15.5); print(PAN[i][0], '今', [(round(m['len']), round(m['ff'], 1)) for m in c], '極大', r and (round(r['len']), round(r['ff'], 1), round(r['G'], 1)))
fig.text(.012, .967, '温度傾度の極大の線は、普段は今の線とほぼ同じ。違いは、風を見ないことと、引けない・曲がる時刻があること', fontsize=18.5, color='#191919'); fig.legend(handles=[Line2D([], [], color=CUR, lw=4.5, label='今の線(前線形成関数 1以上)'), Line2D([], [], color=NEW, lw=4.5, label='温度傾度の極大の線(5 ℃以上を2組以上通る)'), Line2D([], [], color='#7fb2ec', lw=2.6, label='気温差5 ℃以上の2地点'), Line2D([], [], color='#1F4E79', lw=2, label='風(矢印)。数字は気温')], loc='upper left', bbox_to_anchor=(.005, .958), ncol=4, frameon=False, fontsize=13, handlelength=1.6, columnspacing=1.4); fig.savefig(OUT, dpi=105, facecolor='white')
