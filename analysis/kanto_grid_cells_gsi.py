"""格子セルごとの前線の通過回数を、国土地理院の淡色地図(地理院タイル)に重ねた地図にする。

使い方: python3 kanto_grid_cells_gsi.py <grid_cell_counts.npz> <stations.csv> <出力png> <タイルのキャッシュフォルダ>
  - タイル: https://cyberjapandata.gsi.go.jp/xyz/pale/{z}/{x}/{y}.png (淡色地図、ズーム10)
  - タイルはWebメルカトル。経度→x、緯度→y は互いに独立な単調変換なので、格子(経度・緯度の長方形)をそのままメルカトル座標に変換して重ねる。
  - 出典表示: 「地理院タイル(淡色地図)」を図に入れる。
"""
import sys, os, math, io, urllib.request
import numpy as np
from PIL import Image
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from kanto_front_hourly import load_stations

Z = 10
LON0, LON1, LAT0, LAT1 = 139.0, 141.0, 34.9, 37.2


def tile_xy(lon, lat, z=Z):
    n = 2 ** z
    x = (lon + 180) / 360 * n
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    return x, y


def merc(lon, lat, z=Z):
    """タイル座標(小数)。x は右向き、y は下向き(北が小さい)。"""
    n = 2 ** z
    return (np.asarray(lon) + 180) / 360 * n, (1 - np.arcsinh(np.tan(np.radians(lat))) / math.pi) / 2 * n


def get_tile(z, x, y, cache):
    p = f'{cache}/{z}_{x}_{y}.png'
    if not os.path.exists(p):
        req = urllib.request.Request(f'https://cyberjapandata.gsi.go.jp/xyz/pale/{z}/{x}/{y}.png', headers={'User-Agent': 'weather-research-script'})
        open(p, 'wb').write(urllib.request.urlopen(req, timeout=30).read())
    return Image.open(p).convert('RGB')


if __name__ == '__main__':
    d = np.load(sys.argv[1]); S = load_stations(sys.argv[2]); out = sys.argv[3]; cache = sys.argv[4]
    os.makedirs(cache, exist_ok=True)
    x0, y1 = tile_xy(LON0, LAT0); x1, y0 = tile_xy(LON1, LAT1)      # y1: 南端、y0: 北端
    tx0, tx1, ty0, ty1 = int(x0), int(x1), int(y0), int(y1)
    img = Image.new('RGB', ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256))
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            img.paste(get_tile(Z, tx, ty, cache), ((tx - tx0) * 256, (ty - ty0) * 256))
    ext = (tx0, tx1 + 1, ty1 + 1, ty0)                               # imshow の extent: left, right, bottom, top(タイル座標)
    lat, lon = d['lat'], d['lon']
    ex, _ = merc(np.r_[lon - 0.025, lon[-1] + 0.025], lat[0]); _, ey = merc(lon[0], np.r_[lat - 0.025, lat[-1] + 0.025])
    fig, axs = plt.subplots(1, 2, figsize=(14, 8))
    for ax, key, ttl, lab in zip(axs, ('events', 'hours'), ('Front events passing each 5-km cell', 'Hours with a front line in each 5-km cell'),
                                 ('events (16 winters)', 'hours (16 winters)')):
        ax.imshow(img, extent=ext, interpolation='bilinear')
        z = np.ma.masked_where(d[key] <= 0, d[key])
        m = ax.pcolormesh(ex, ey, z, cmap='plasma', alpha=0.6, shading='flat')
        sx, sy = merc([v[1] for v in S.values()], [v[0] for v in S.values()])
        ax.scatter(sx, sy, s=5, c='k', zorder=3)
        ax.set_xlim(*merc(LON0, LAT0)[0:1], merc(LON1, LAT0)[0]); ax.set_ylim(merc(LON0, LAT0)[1], merc(LON0, LAT1)[1])
        lt = np.arange(35, 37.1, 0.5); ln = np.arange(139, 141.1, 0.5)
        ax.set_xticks(merc(ln, 36)[0]); ax.set_xticklabels([f'{v:.1f}E' for v in ln]); ax.set_yticks(merc(139, lt)[1]); ax.set_yticklabels([f'{v:.1f}N' for v in lt])
        ax.grid(color='gray', lw=0.3, alpha=0.5); ax.set_title(ttl, fontsize=11)
        plt.colorbar(m, ax=ax, shrink=0.7, label=lab)
    fig.suptitle('Grid-based fronts on the GSI pale map, Dec-Feb 2009/10-2024/25 (180 events). Base map: GSI Tiles (pale). Dots = stations', fontsize=10)
    fig.tight_layout(); fig.savefig(out, dpi=90)
