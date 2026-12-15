"""月別・時間帯別の前線通過の地図(地理院淡色地図に重ねる)。kanto_grid_cells_gsi.py のタイル取得関数を使う。
使い方: python3 kanto_grid_cells_split_plot.py <grid_cell_split.npz> <stations.csv> <出力フォルダ> <タイルのキャッシュ>
  指標は「事例数」。色の上限は全パネル共通(比べやすくするため)。タイトルに事例数、右上に最大値を書く。
"""
import sys, os, numpy as np
from PIL import Image
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import kanto_grid_cells_gsi as G
from kanto_front_hourly import load_stations

d = np.load(sys.argv[1]); S = load_stations(sys.argv[2]); O = sys.argv[3]; cache = sys.argv[4]
x0, y1 = G.tile_xy(G.LON0, G.LAT0); x1, y0 = G.tile_xy(G.LON1, G.LAT1)
tx0, tx1, ty0, ty1 = int(x0), int(x1), int(y0), int(y1)
img = Image.new('RGB', ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256))
for tx in range(tx0, tx1 + 1):
    for ty in range(ty0, ty1 + 1): img.paste(G.get_tile(G.Z, tx, ty, cache), ((tx - tx0) * 256, (ty - ty0) * 256))
ext = (tx0, tx1 + 1, ty1 + 1, ty0)
lat, lon = d['lat'], d['lon']
ex, _ = G.merc(np.r_[lon - 0.025, lon[-1] + 0.025], lat[0]); _, ey = G.merc(lon[0], np.r_[lat - 0.025, lat[-1] + 0.025])
sx, sy = G.merc([v[1] for v in S.values()], [v[0] for v in S.values()])


def panels(arrs, titles, fn, ncol, suptitle):
    vmax = max(a.max() for a in arrs); n = len(arrs); nrow = -(-n // ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 6.4 * nrow), squeeze=False)
    for k, ax in enumerate(axs.ravel()):
        if k >= n: ax.axis('off'); continue
        ax.imshow(img, extent=ext, interpolation='bilinear')
        z = np.ma.masked_where(arrs[k] <= 0, arrs[k]); m = ax.pcolormesh(ex, ey, z, cmap='plasma', alpha=0.6, shading='flat', vmin=0, vmax=vmax)
        ax.scatter(sx, sy, s=3, c='k', zorder=3)
        ax.set_xlim(G.merc(G.LON0, G.LAT0)[0], G.merc(G.LON1, G.LAT0)[0]); ax.set_ylim(G.merc(G.LON0, G.LAT0)[1], G.merc(G.LON0, G.LAT1)[1])
        lt = np.arange(35, 37.1, 0.5); ln = np.arange(139, 141.1, 0.5)
        ax.set_xticks(G.merc(ln, 36)[0]); ax.set_xticklabels([f'{v:.1f}E' for v in ln], fontsize=7)
        ax.set_yticks(G.merc(139, lt)[1]); ax.set_yticklabels([f'{v:.1f}N' for v in lt], fontsize=7)
        ax.set_title(f'{titles[k]}  (max {int(arrs[k].max())})', fontsize=10)
    fig.colorbar(m, ax=axs.ravel().tolist(), shrink=0.6, label='events per cell (16 winters)')
    fig.suptitle(suptitle + '  Base map: GSI Tiles (pale)', fontsize=10)
    fig.savefig(f'{O}/{fn}', dpi=85); plt.close(fig)


nm, nb = d['n_ev_m'], d['n_ev_b']
panels(list(d['ev_m']), [f'{m} (n={n} events)' for m, n in zip(['Dec', 'Jan', 'Feb'], nm)], 'grid_cell_by_month.png', 3,
       'Front-passage events per 5-km cell by month (classified by event start), 2009/10-2024/25.')
panels(list(d['ev_b']), [f'{b} JST (n={n} events)' for b, n in zip(['00-05', '06-11', '12-17', '18-23'], nb)], 'grid_cell_by_time.png', 4,
       'Front-passage events per 5-km cell by time of day (classified by event start), 2009/10-2024/25.')
