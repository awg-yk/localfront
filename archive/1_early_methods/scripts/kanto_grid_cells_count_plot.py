"""0.05°セル(検出の格子と同じ)の前線通過の地図(地理院淡色地図に重ねる)。3枚を出す。
  grid_cells_winter.png : 冬(12〜2月)の事例数と時間数
  grid_cells_months.png : 12か月の事例数(色の上限は共通)
  grid_cells_winter_time.png: 冬の時間帯別(事例の開始時刻、JST)の事例数(色の上限は共通)
使い方: python3 kanto_grid_cells_count_plot.py <grid_cell_count.npz> <stations.csv> <出力フォルダ> <タイルのキャッシュ>
"""
import sys, numpy as np
from PIL import Image
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import kanto_grid_cells_gsi as G
from kanto_common import load_stations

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
ev, hr, n = d['ev'], d['hours'], d['n_ev']
WIN = [11, 0, 1]
MN = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']


def draw(ax, a, vmax, title):
    ax.imshow(img, extent=ext, interpolation='bilinear')
    m = ax.pcolormesh(ex, ey, np.ma.masked_where(a <= 0, a), cmap='plasma', alpha=0.6, shading='flat', vmin=0, vmax=vmax)
    ax.scatter(sx, sy, s=4, c='k', zorder=3)
    ax.set_xlim(G.merc(G.LON0, G.LAT0)[0], G.merc(G.LON1, G.LAT0)[0]); ax.set_ylim(G.merc(G.LON0, G.LAT0)[1], G.merc(G.LON0, G.LAT1)[1])
    lt = np.arange(35, 37.1, 0.5); ln = np.arange(139, 141.1, 0.5)
    ax.set_xticks(G.merc(ln, 36)[0]); ax.set_xticklabels([f'{v:.1f}E' for v in ln], fontsize=7)
    ax.set_yticks(G.merc(139, lt)[1]); ax.set_yticklabels([f'{v:.1f}N' for v in lt], fontsize=7)
    ax.set_title(title, fontsize=10); return m


def grid(arrs, titles, nrow, ncol, fn, sup, lab, size):
    vmax = max(a.max() for a in arrs)
    fig, axs = plt.subplots(nrow, ncol, figsize=size, squeeze=False)
    for a, t, ax in zip(arrs, titles, axs.ravel()): m = draw(ax, a, vmax, f'{t}  (max {int(a.max())})')
    fig.colorbar(m, ax=axs.ravel().tolist(), shrink=0.6, label=lab)
    fig.suptitle(sup + '  0.05-deg cells. Base map: GSI Tiles (pale)', fontsize=10); fig.savefig(f'{O}/{fn}', dpi=80); plt.close(fig)


# 冬の合計(事例数と時間数は色の範囲が違うので別々に描く)
fig, axs = plt.subplots(1, 2, figsize=(13, 7.5))
nw = int(n[WIN].sum())
for ax, a, t, lab in zip(axs, (ev[WIN].sum((0, 1)), hr[WIN].sum((0, 1))), (f'Events (n={nw})', 'Hours with a front line'), ('events (16 winters)', 'hours (16 winters)')):
    m = draw(ax, a, a.max(), f'{t}  (max {int(a.max())})'); plt.colorbar(m, ax=ax, shrink=0.7, label=lab)
fig.suptitle('Fronts per 0.05-deg cell, Dec-Feb 2010-2025.  Base map: GSI Tiles (pale). Dots = stations', fontsize=10)
fig.tight_layout(); fig.savefig(f'{O}/2_frequency/grid_cells_winter.png', dpi=85); plt.close(fig)

grid([ev[m].sum(0) for m in range(12)], [f'{MN[m]} (n={n[m].sum()})' for m in range(12)], 3, 4, '2_frequency/grid_cells_months.png',
     'Front-passage events per cell by month (event start), 2010-2025, winter criteria applied to all months.', 'events per cell (16 years)', (17, 19))
grid([ev[WIN, b].sum(0) for b in range(4)], [f'{h} JST (n={n[WIN, b].sum()})' for b, h in enumerate(['00-05', '06-11', '12-17', '18-23'])], 1, 4,
     '2_frequency/grid_cells_winter_time.png', 'Front-passage events per cell by time of day (event start), Dec-Feb 2010-2025.', 'events per cell (16 winters)', (21, 7))

# 月別の事例数(時間帯で色分け)の棒グラフ。事例数はセルの大きさに関係しない。
cols = ['#3b4cc0', '#f2a33a', '#e0453a', '#5a2d82']; labs = ['00-05', '06-11', '12-17', '18-23']
fig, ax = plt.subplots(figsize=(9, 4.5)); b = np.zeros(12)
for i in range(4):
    ax.bar(range(12), n[:, i] / 16, bottom=b, color=cols[i], label=f'{labs[i]} JST'); b += n[:, i] / 16
ax.set_xticks(range(12)); ax.set_xticklabels(MN); ax.set_ylabel('events per year'); ax.legend(title='event start', fontsize=8)
ax.set_title('Grid-detected fronts per month (2010-2025, winter criteria)', fontsize=11)
fig.tight_layout(); fig.savefig(f'{O}/2_frequency/grid_front_monthly_bar.png', dpi=90)
