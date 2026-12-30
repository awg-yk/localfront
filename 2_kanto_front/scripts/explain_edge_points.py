"""説明用: 5 ℃以上の辺の上に前線の点を決める案(kanto_edge_point_test.py)。左・中 = 1時刻の例、右 = 風の比と、測定局で見た境目の位置。
使い方: python3 explain_edge_points.py <hourly.pkl> <地点.csv> <viewer> <出力.png> <標高タイル> <ax.csv> <時刻>"""
import sys; OUT, DEM, AX, TM = sys.argv[4:8]; sys.argv = sys.argv[:5] + ['-']
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.colors import ListedColormap
from kanto_dem import load_dem
import kanto_grid as K, kanto_edge_point_test as T, kanto_step_field_test as Q
plt.rcParams.update({'font.family': 'IPAPGothic', 'font.size': 14}); E, sea, px, py = load_dem(sys.argv[3], DEM); lo = lambda q: (px(np.asarray(q)[..., 0] / K.KX + 140), py(np.asarray(q)[..., 1] / K.KY + 36)); t = pd.Timestamp(TM); A = Q.Data(pd.DatetimeIndex([t])); S = A.sel(t); P = T.points(*S); now = [l for _, u, l in Q.lines_now() if u == t]
f, ax = plt.subplots(1, 3, figsize=(21, 8.6), gridspec_kw=dict(width_ratios=[1, 1, .95], wspace=.06)); xy = Q.xy
for a, m, c, h in ((ax[0], '案A', '#d9602f', '案A(風の比)で決めた点を結ぶ'), (ax[1], '補間の気温', '#8a2be2', '気温の真ん中の点を結ぶ')):
    a.imshow(sea.astype(float), cmap=ListedColormap(['#F6F4EE', '#DDE9F4']), extent=(0, E.shape[1], E.shape[0], 0), interpolation='nearest'); pt = {}
    for e, i, j, dT, x, *_ in P: a.plot(*lo(xy[[i, j]]), color='#8c9aa5', lw=1.8, zorder=2); pt[e] = xy[i] + (xy[j] - xy[i]) * x[m]
    for q in T.TRI:
        z = [T.ED.get((min(u, v), max(u, v))) for u, v in ((q[0], q[1]), (q[1], q[2]), (q[0], q[2]))]; z = [k for k in z if k in pt]
        if len(z) == 2: a.plot(*lo(np.array([pt[k] for k in z])), color=c, lw=4.5, zorder=4, path_effects=[pe.Stroke(linewidth=7, foreground='w'), pe.Normal()])
    a.scatter(*lo(np.array(list(pt.values()))), s=80, color=c, edgecolors='w', zorder=5)
    if now: a.plot(*lo(now[0]), color='#191919', lw=2.6, ls=(0, (4, 2)), zorder=6)
    a.quiver(*lo(xy), S[2], S[1], color='#333', scale=115, width=.004, zorder=3); a.scatter(*lo(xy), s=14, color='#333', zorder=3); a.set(xlim=(px(138.95), px(141.0)), ylim=(min(py(34.85), E.shape[0]), py(36.6)), xticks=[], yticks=[]); [s.set_visible(False) for s in a.spines.values()]; a.set_title(h, loc='left', fontsize=18)
ax[0].text(.02, .02, f'{t:%Y-%m-%d %H時}\n灰 = 5 ℃以上の辺、黒の破線 = 今の線', transform=ax[0].transAxes, fontsize=13)
D = pd.read_csv(AX); b = ax[2]; bins = np.array([0, .1, .2, .3, .4, .5, .6, .8, 1.001]); g = D.groupby(pd.cut(D['案A'], bins, right=False)); c = g['案A'].mean(); q = g.x.quantile([.25, .5, .75]).unstack(); b.plot([0, 1], [0, 1], color='#d9602f', lw=2.5, ls='--'); b.text(.68, .76, '案Aのとおりなら', color='#a8431a', rotation=40, ha='center'); b.errorbar(c, q[.5], yerr=[q[.5] - q[.25], q[.75] - q[.5]], fmt='o', color='#1f5fa8', ms=10, lw=2, capsize=4); b.text(.03, .82, '青 = 測定局で見た境目\n(中央値と、中ほど半分の範囲)', color='#174a80'); b.set(xlim=(0, 1), ylim=(0, 1), xlabel='案Aの位置(寒気側の風 ÷ 両側の風の合計)', ylabel='実際の境目の位置(0 = 寒気側の地点、1 = 暖気側の地点)'); b.yaxis.set_label_position('right'); b.yaxis.tick_right(); b.spines[['top', 'left']].set_visible(False); b.set_aspect('equal'); b.set_title('風の比で動くのは、案Aの約6分の1', loc='left', fontsize=18); f.savefig(OUT, dpi=105, bbox_inches='tight')
