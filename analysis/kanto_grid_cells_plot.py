"""格子セルごとの前線の通過回数(事例数・時間)の地図。使い方: python3 kanto_grid_cells_plot.py <npz> <stations.csv> <出力png>"""
import sys, math
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from kanto_front_hourly import load_stations

d = np.load(sys.argv[1]); S = load_stations(sys.argv[2])
lat, lon = d['lat'], d['lon']
fig, axs = plt.subplots(1, 2, figsize=(13, 6.2))
for ax, key, ttl in zip(axs, ('events', 'hours'), ('Number of front events passing each 5-km cell', 'Hours with a front line in each 5-km cell')):
    z = np.where(d[key] > 0, d[key], np.nan)
    im = ax.pcolormesh(lon - 0.025, lat - 0.025, z, cmap='viridis', shading='auto')
    ax.scatter([v[1] for v in S.values()], [v[0] for v in S.values()], s=6, c='k', zorder=3)
    ax.set_aspect(1 / math.cos(math.radians(36))); ax.set_xlim(139, 141); ax.set_ylim(34.9, 37.2)
    ax.set_title(ttl, fontsize=10); ax.set_xlabel('lon (E)'); ax.set_ylabel('lat (N)')
    plt.colorbar(im, ax=ax, shrink=0.8, label='events (16 winters)' if key == 'events' else 'hours (16 winters)')
fig.suptitle('Grid-based fronts, Dec-Feb 2009/10-2024/25 (|grad T| top 5%, length >= 50 km, wind diff >= 2 m/s; black dots = stations)', fontsize=10)
fig.tight_layout(); fig.savefig(sys.argv[3], dpi=90)
