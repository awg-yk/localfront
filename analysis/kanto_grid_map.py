"""格子法で検出した事例の最盛期の図: 気温(色)、等温線(2 ℃ごと)、前線ライン(赤、G>=G_THR かつ Δv>=DV_MIN)、地点の風(矢印)。
使い方: python3 kanto_grid_map.py <hourly.pkl> <stations.csv> <事例csv> <出力png>
"""
import sys, pickle, math
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import kanto_grid as K, kanto_grid_detect as D
from kanto_front_hourly import load_stations

A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); E = pd.read_csv(sys.argv[3], parse_dates=['start', 'end', 'peak'])
names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
n = len(E); cols = 4; rows = (n + cols - 1) // cols
fig, axs = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.4 * rows), squeeze=False)
for ax in axs.ravel(): ax.axis('off')
for ax, r in zip(axs.ravel(), E.itertuples()):
    ax.axis('on'); t = r.peak
    T = np.array([A[k].temp.get(t, np.nan) for k in names])
    ws = np.array([A[k].ws.get(t, np.nan) for k in names]); wd = np.array([A[k].wd.get(t, np.nan) for k in names])
    Vs = -ws * np.cos(np.radians(wd)); Vs[ws == 0] = 0
    F = K.interp(xy, T, mask); G, TFP, nx, ny = K.gradients(F); V = K.interp(xy, Vs, mask)
    im = ax.pcolormesh(K.GX, K.GY, F, cmap='coolwarm', shading='auto')
    ax.contour(K.GX, K.GY, F, levels=np.arange(-10, 30, 2), colors='k', linewidths=0.4)
    for run in K.front_runs(G, TFP, nx, ny, V, D.G_THR, D.L_MIN):
        if run['dv'] >= D.DV_MIN:
            ax.plot(run['xy'][:, 0], run['xy'][:, 1], color='red', lw=3)
    u = -ws * np.sin(np.radians(wd)); v = -ws * np.cos(np.radians(wd))
    ax.quiver(xy[:, 0], xy[:, 1], u, v, scale=60, width=0.004)
    ax.set_aspect(1); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f'{t:%Y-%m-%d %H}h JST (peak)\n{r.start:%m/%d %H}h - {r.end:%m/%d %H}h, {r.hours} h', fontsize=9)
    plt.colorbar(im, ax=ax, shrink=0.7, label='T (C)')
fig.suptitle(f'Grid-based fronts (red: |grad T| >= {D.G_THR} C/100km [winter top 5%], length >= {D.L_MIN:g} km, cross-front wind diff >= {D.DV_MIN:g} m/s)', fontsize=10)
fig.tight_layout(); fig.savefig(sys.argv[4], dpi=80)
