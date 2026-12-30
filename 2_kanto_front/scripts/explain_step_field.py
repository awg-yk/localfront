"""説明用: 60地点の気温と風を「暖気」「寒気」の2つの一定値(矩形)に分けたときの境目と、今の線(kanto_step_field_test.py の groups・border)。
使い方: python3 explain_step_field.py <hourly.pkl> <地点.csv> <viewer> <標高タイル> <出力.png> '時刻|見出し' ×6"""
import sys
HP, SPT, VW, DEM, OUT = sys.argv[1:6]; PAN = [a.split('|') for a in sys.argv[6:]]; sys.argv = [sys.argv[0], HP, SPT, VW, '-']
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from kanto_dem import load_dem
import kanto_grid as K, kanto_step_field_test as Q
plt.rcParams.update({'font.family': 'IPAPGothic', 'font.size': 14}); CUR, NEW, HOT, COLD = '#191919', '#8a2be2', '#d9602f', '#2f6fb5'; E, sea, px, py = load_dem(VW, DEM); X, Y = (np.array([g(Q.S[n][k]) for n in Q.N]) for g, k in ((px, 1), (py, 0))); lo = lambda q: (px(q[:, 0] / K.KX + 140), py(q[:, 1] / K.KY + 36)); now = {t: q for _, t, q in Q.lines_now()}; A = Q.Data(pd.DatetimeIndex([t for t, _ in PAN])); W = lambda w: [pe.Stroke(linewidth=w + 3, foreground='w'), pe.Normal()]
fig, ax = plt.subplots(2, 3, figsize=(18.6, 14.2)); fig.subplots_adjust(left=.01, right=.99, top=.865, bottom=.01, wspace=.02, hspace=.085)
for a, (t, h) in zip(ax.flat, PAN):
    t = pd.Timestamp(t); T, V, U = A.sel(t); g, ok = Q.groups(T, V, U); a.imshow(sea.astype(float), cmap=ListedColormap(['#F6F4EE', '#DDE9F4']), extent=(0, E.shape[1], E.shape[0], 0), interpolation='nearest')
    for k, b in enumerate(Q.border(g, ok)): a.plot(*lo(b), color=NEW, lw=5 if k == 0 else 2.6, zorder=3, path_effects=W(5 if k == 0 else 2.6))
    if t in now: a.plot(*lo(now[t]), color=CUR, lw=4, zorder=4, path_effects=W(4))
    a.scatter(X[ok & g], Y[ok & g], s=95, c=HOT, edgecolors='w', linewidths=1.2, zorder=5); a.scatter(X[ok & ~g], Y[ok & ~g], s=75, c=COLD, marker='s', edgecolors='w', linewidths=1.2, zorder=5); a.quiver(X, Y, U, V, color='#222', scale=115, width=.0042, zorder=6)
    for x, y, z in zip(X, Y, T):
        if np.isfinite(z): a.annotate(f'{z:.0f}', (x, y), xytext=(6, -15), textcoords='offset points', fontsize=11, color='#333', zorder=7, path_effects=[pe.Stroke(linewidth=2.5, foreground='w'), pe.Normal()])
    f = lambda q: f'{T[ok & q].mean():.0f} ℃'; a.set_xlim(px(138.75), px(141.0)); a.set_ylim(min(py(34.85), E.shape[0]), py(36.85)); a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]; a.set_title(f'{h}\n{t:%Y-%m-%d %H時}  平均気温: 暖気 {f(g)}、寒気 {f(~g)}', loc='left', fontsize=16)
fig.text(.012, .963, '地点を「暖気」と「寒気」の2つに分けるだけでも、はっきりした前線なら今の線とほぼ同じ所に境目が出る', fontsize=21, color='#191919')
fig.legend(handles=[Line2D([], [], color=CUR, lw=4, label='今の線'), Line2D([], [], color=NEW, lw=5, label='2つに分けた境目(太い線 = 一番長いもの)'), Line2D([], [], color=HOT, marker='o', ls='', ms=10, label='暖気の地点'), Line2D([], [], color=COLD, marker='s', ls='', ms=9, label='寒気の地点'), Line2D([], [], color='#222', lw=2, label='風(矢印)。数字は気温')], loc='upper left', bbox_to_anchor=(.008, .955), ncol=5, frameon=False, fontsize=15); fig.savefig(OUT, dpi=110)
