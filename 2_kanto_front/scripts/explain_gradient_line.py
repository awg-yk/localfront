"""今の線(前線形成関数で引く)と、「温度傾度の極大に線を引き、低気圧性の風の変化を確かめる」案(2026-12-29、ユーザーの案。kanto_gradient_line_test.py)の見比べの図。採用はしていない。
赤茶の実線 = 低気圧性(風速込みか風向だけのどちらか。cyc > 0 または cyd > 0)で条件を満たす線、赤茶の破線 = 温度傾度の極大の線だが低気圧性でない(条件を満たさない)。5 ℃以上の組と交わる線のうち、温度傾度の合計が一番大きい1本。
使い方: python3 explain_gradient_line.py <hourly.pkl> <地点.csv> <data> <viewer> <標高タイル> <出力.png> <題> '時刻|見出し' …(6つ)"""
import sys, pickle
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from kanto_dem import load_dem
import kanto_grid as K, kanto_front_line as FL, kanto_strong_lines as SL, kanto_gradient_line_test as GL
HP, SPT, D, VW, DEM, OUT, TTL = sys.argv[1:8]; plt.rcParams.update({'font.family': 'IPAPGothic', 'font.size': 14}); CUR, NEW = '#191919', '#c2410c'; PAN = [tuple(a.split('|')) for a in sys.argv[8:]]; IX = pd.DatetimeIndex([t for t, _ in PAN])
G = GL.setup(HP, SPT, IX); xy, T, V, U, A, B, DS = (G[k] for k in ('xy', 'T', 'V', 'U', 'A', 'B', 'DS')); PK = FL.picks(D); E, sea, px, py = load_dem(VW, DEM); X, Y = np.array([px(G['S'][n][1]) for n in G['N']]), np.array([py(G['S'][n][0]) for n in G['N']]); lo = lambda q: (px(q[:, 0] / K.KX + 140), py(q[:, 1] / K.KY + 36))
fig, ax = plt.subplots(2, 3, figsize=(18.6, 14.2)); fig.subplots_adjust(left=.01, right=.99, top=.865, bottom=.01, wspace=.02, hspace=.085)
for a, i in zip(ax.flat, range(len(PAN))):
    F = GL.field(G, i); p = GL.prep(F); c = FL.lines(*F, 0.0, pick=PK[IX[i]]) if IX[i] in PK else []; L = [m for m in GL.lines(p, 0.0) if (GL.pairs(G, i, m) >= SL.T_MIN).any()]; ok = [m for m in L if m['cyd'] > 0 or m['cyc'] > 0]; r = max(ok or L, key=lambda m: m['G'] * m['len'], default=None); d = np.abs(T[i][A] - T[i][B]) / np.minimum(DS, 10) * 10; hot = np.nan_to_num(d).round(3) >= SL.T_MIN
    a.imshow(sea.astype(float), cmap=ListedColormap(['#F6F4EE', '#DDE9F4']), extent=(0, E.shape[1], E.shape[0], 0), interpolation='nearest'); a.add_collection(LineCollection([[(X[u], Y[u]), (X[v], Y[v])] for u, v in zip(A[hot], B[hot])], colors='#7fb2ec', lw=2.6, zorder=2)); W = lambda w: [pe.Stroke(linewidth=w + 3, foreground='w'), pe.Normal()]
    for m in c: a.plot(*lo(m['xy']), color=CUR, lw=4.5, zorder=4, path_effects=W(4.5))
    if r: a.plot(*lo(r['xy']), color=NEW, lw=4.5, zorder=4, ls='-' if ok else (0, (2.2, 1.2)), path_effects=W(4.5) if ok else None)
    a.quiver(X, Y, U[i], V[i], color='#1F4E79', scale=115, width=.0046, zorder=5)
    for x, y, z in zip(X, Y, T[i]):
        if np.isfinite(z): a.annotate(f'{z:.0f}', (x, y), xytext=(3, -13), textcoords='offset points', fontsize=11, color='#444', zorder=6, path_effects=[pe.Stroke(linewidth=2.5, foreground='w'), pe.Normal()])
    a.set_xlim(px(138.75), px(141.0)); a.set_ylim(min(py(34.85), E.shape[0]), py(36.85)); a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]; a.set_title(f'{PAN[i][1]}\n{IX[i]:%Y-%m-%d %H時}' + (f'  低気圧性か: 風速込み {"○" if r["cyc"] > 0 else "×"}、風向だけ {"○" if r["cyd"] > 0 else "×"}' if r else ''), loc='left', fontsize=15.5); print(PAN[i][0], '今', [round(m['len']) for m in c], '極大', r and [round(r[k], 1) for k in ('len', 'G', 'cyc', 'cyd', 'ang', 'conv', 'ff')])
fig.text(.012, .963, TTL, fontsize=21, color='#191919'); fig.legend(handles=[Line2D([], [], color=CUR, lw=4.5, label='今の線'), Line2D([], [], color=NEW, lw=4.5, label='温度傾度の極大の線(低気圧性あり)'), Line2D([], [], color=NEW, lw=4.5, ls=(0, (2.2, 1.2)), label='同(低気圧性なし = 条件を満たさない)'), Line2D([], [], color='#7fb2ec', lw=2.6, label='気温差5 ℃以上の2地点'), Line2D([], [], color='#1F4E79', lw=2, label='風(矢印)。数字は気温')], loc='upper left', bbox_to_anchor=(.005, .955), ncol=5, frameon=False, fontsize=14, handlelength=2.2, columnspacing=1.6); fig.savefig(OUT, dpi=90, facecolor='white')
