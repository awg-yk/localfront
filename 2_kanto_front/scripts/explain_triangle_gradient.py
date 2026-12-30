"""三角形ごとの温度傾度と、F ≥ 1 の領域に引いた線の図(2026-12-30、ユーザーの案の試し。採用していない)。使い方: python3 explain_triangle_gradient.py <hourly.pkl> <地点.csv> <data> <出力.png>"""
import sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.family': 'IPAGothic', 'font.size': 15})
from matplotlib.collections import PolyCollection
import kanto_grid as K, kanto_region_line_test as RT, kanto_triangle_gradient_line_test as TG
RT.setup(*sys.argv[1:4]); TG.tri_setup(); xy = RT.C['xy']; use = TG.ED.copy(); e = np.stack([np.hypot(*(xy[TG.TS[:, a]] - xy[TG.TS[:, b]]).T) for a, b in ((0, 1), (1, 2), (0, 2))], 1).max(1) <= TG.SL.DMAX
fig, ax = plt.subplots(1, 3, figsize=(20, 7.4))
for a, t in zip(ax, map(pd.Timestamp, ('2023-12-15 21:00', '2015-12-10 21:00', '2025-02-12 22:00'))):
    i = RT.H.get_loc(t); m, p, on, g, Q = TG.draw(i); pc = PolyCollection(xy[TG.TS[e]], array=np.ma.masked_invalid(g[e]), cmap='Oranges', edgecolors='#999', linewidths=.6); pc.set_clim(0, 6); a.add_collection(pc); a.contour(RT.X2, RT.Y2, on.astype(float), [.5], colors='#6a3d9a', linewidths=2.5)
    for x, y, v in zip(*xy.T, RT.C['T'][i]):
        if np.isfinite(v): a.text(x, y, f'{v:.0f}', ha='center', va='center', fontsize=12, bbox=dict(boxstyle='round,pad=.1', fc='w', ec='none', alpha=.8), zorder=5, clip_on=True)
    for k, co, w in (('今', 'k', 5), ('道GT', '#1f6fd0', 3.5)): q = Q[k]; a.plot(*q.T, color='w', lw=w + 2.5, zorder=6); a.plot(*q.T, color=co, lw=w, zorder=7)
    a.set_title(f'{t:%Y年%-m月%-d日%-H時}'); a.set(xlim=(-88, 85), ylim=(-105, 75), aspect='equal', xticks=[], yticks=[])
cb = fig.colorbar(pc, ax=ax, shrink=.9, pad=.01); cb.set_label('三角形の温度傾度(℃/10 km)'); fig.suptitle('黒 = 今の線、青 = 三角形の温度傾度が大きい所を通る線、紫の枠 = 前線形成関数が1以上、数字 = 気温(℃)', fontsize=19, y=.99); fig.savefig(sys.argv[4], dpi=78, facecolor='white', bbox_inches='tight')
