"""12か月の前線通過の事例数の地図(地理院淡色地図に重ねる)と、月別の事例数の棒グラフ(時間帯で色分け)。
使い方: python3 kanto_grid_cells_allmonths_plot.py <grid_cell_allmonths.npz> <stations.csv> <出力フォルダ> <タイルのキャッシュ>
色の上限は12パネル共通。冬以外の月は冬の検出条件をそのまま当てはめた試行。
"""
import sys, numpy as np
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
MN = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
ev = d['ev_m']; n = d['n_ev_m']; vmax = ev.max()

fig, axs = plt.subplots(3, 4, figsize=(17, 19))
for k, ax in enumerate(axs.ravel()):
    ax.imshow(img, extent=ext, interpolation='bilinear')
    z = np.ma.masked_where(ev[k] <= 0, ev[k]); m = ax.pcolormesh(ex, ey, z, cmap='plasma', alpha=0.6, shading='flat', vmin=0, vmax=vmax)
    ax.scatter(sx, sy, s=3, c='k', zorder=3)
    ax.set_xlim(G.merc(G.LON0, G.LAT0)[0], G.merc(G.LON1, G.LAT0)[0]); ax.set_ylim(G.merc(G.LON0, G.LAT0)[1], G.merc(G.LON0, G.LAT1)[1])
    lt = np.arange(35, 37.1, 0.5); ln = np.arange(139, 141.1, 0.5)
    ax.set_xticks(G.merc(ln, 36)[0]); ax.set_xticklabels([f'{v:.1f}E' for v in ln], fontsize=7)
    ax.set_yticks(G.merc(139, lt)[1]); ax.set_yticklabels([f'{v:.1f}N' for v in lt], fontsize=7)
    ax.set_title(f'{MN[k]}  (n={n[k]} events, max {int(ev[k].max())})', fontsize=11)
fig.colorbar(m, ax=axs.ravel().tolist(), shrink=0.5, label='events per cell (16 years)')
fig.suptitle('Front-passage events per 5-km cell by month (event start), 2010-2025, winter criteria applied to all months.  Base map: GSI Tiles (pale)', fontsize=11)
fig.savefig(f'{O}/grid_cell_all_months.png', dpi=75); plt.close(fig)

nb = d['n_ev_mb']; cols = ['#3b4cc0', '#f2a33a', '#e0453a', '#5a2d82']; labs = ['00-05', '06-11', '12-17', '18-23']
fig, ax = plt.subplots(figsize=(9, 4.5)); b = np.zeros(12)
for i in range(4):
    ax.bar(range(12), nb[:, i] / 16, bottom=b, color=cols[i], label=f'{labs[i]} JST'); b += nb[:, i] / 16
ax.set_xticks(range(12)); ax.set_xticklabels(MN); ax.set_ylabel('events per year'); ax.legend(title='event start', fontsize=8)
ax.set_title('Grid-detected fronts per month (2010-2025, winter criteria)', fontsize=11)
fig.tight_layout(); fig.savefig(f'{O}/grid_front_monthly_bar.png', dpi=90)
