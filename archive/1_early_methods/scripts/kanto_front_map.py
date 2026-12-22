"""確認用の天気図: 気温の等値線(2 ℃ごと)、風(矢印)、境界ペア(赤線)を、指定した時刻に描く。
使い方: python3 kanto_front_map.py <hourly.pkl> <stations.csv> <出力png> <時刻1> <時刻2> ... (例 '2024-02-19 09:00')
"""
import sys, math
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.tri as mtri
from kanto_front_hourly import load_stations
import kanto_front_hourly as H

A = __import__('pickle').load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); out = sys.argv[3]; times = [pd.Timestamp(x) for x in sys.argv[4:]]
A = {k: v.loc['2023-11-28':'2024-03-02'] for k, v in A.items()}
q = dict(H.P); q['DT'] = 3.0
E, pairs = H.edges_by_hour(A, S, q)
names = [n for n in S if n in A]
n = len(times); cols = min(n, 3); rows = (n + cols - 1) // cols
fig, axs = plt.subplots(rows, cols, figsize=(5.2 * cols, 5 * rows), squeeze=False)
for ax in axs.ravel(): ax.axis('off')
for ax, t in zip(axs.ravel(), times):
    ax.axis('on')
    T = pd.Series({k: A[k].temp.get(t, np.nan) for k in names}).dropna()
    lon = np.array([S[k][1] for k in T.index]); lat = np.array([S[k][0] for k in T.index])
    tri = mtri.Triangulation(lon, lat); tri.set_mask(mtri.TriAnalyzer(tri).get_flat_tri_mask(0.05))
    lv = np.arange(np.floor(T.min()), np.ceil(T.max()) + 1, 2)
    cs = ax.tricontour(tri, T.values, levels=lv, colors='gray', linewidths=0.8)
    ax.clabel(cs, fmt='%d', fontsize=7)
    sc = ax.scatter(lon, lat, c=T.values, cmap='coolwarm', s=28, zorder=3, edgecolors='k', linewidths=0.3)
    for k in names:
        ws = A[k].ws.get(t, np.nan); wd = A[k].wd.get(t, np.nan)
        if np.isfinite(ws) and np.isfinite(wd) and ws > 0:
            ax.arrow(S[k][1], S[k][0], -0.06 * ws * math.sin(math.radians(wd)) / 3, -0.06 * ws * math.cos(math.radians(wd)) / 3 * 1.0,
                     head_width=0.025, color='k', lw=0.6, zorder=4)
    for kk in np.where(E.loc[t].values)[0]:
        i, j = pairs[kk]; ax.plot([S[i][1], S[j][1]], [S[i][0], S[j][0]], color='red', lw=2, zorder=2)
    ax.set_xlim(139.0, 141.0); ax.set_ylim(34.9, 37.2); ax.set_aspect(1 / math.cos(math.radians(36)))
    ax.set_title(f'{t:%Y-%m-%d %H}:00 JST  (red = boundary pairs: {int(E.loc[t].sum())})', fontsize=9)
fig.colorbar(sc, ax=axs.ravel().tolist(), shrink=0.6, label='temp (C)')
fig.savefig(out, dpi=85, bbox_inches='tight')
