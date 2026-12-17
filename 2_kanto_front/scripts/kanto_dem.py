"""国土地理院の標高タイル(DEM10B、ズーム10)を、viewer/map.jpg と同じ範囲・同じ画素でつなぐ。
load_dem(<viewer>, <標高タイルのフォルダ>) → (標高の配列 [m]、海の配列(True = 海)、経度→画素x、緯度→画素y)
海 = 値のない画素のうち画像の端につながるもの(湖沼は陸とする)。"""
import json, math
import numpy as np
from scipy import ndimage


def load_dem(viewer, dem_dir):
    meta = json.load(open(f'{viewer}/events.json')); Z = 2 ** meta['zoom']; TX0, TY0 = meta['tx0'], meta['ty0']
    NXT, NYT = meta['w'] // 256, meta['h'] // 256
    E = np.full((NYT * 256, NXT * 256), np.nan)
    for i in range(NXT):
        for j in range(NYT):
            try:
                rows = [l.strip().split(',') for l in open(f'{dem_dir}/10_{TX0 + i}_{TY0 + j}.txt') if l.strip()]
                if len(rows) == 256:
                    E[j * 256:(j + 1) * 256, i * 256:(i + 1) * 256] = np.array([[np.nan if v == 'e' else float(v) for v in r] for r in rows])
            except (OSError, ValueError):
                pass
    lab, _ = ndimage.label(np.isnan(E))
    edge = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]); sea = np.isin(lab, edge[edge > 0])
    px = lambda lon: ((lon + 180) / 360 * Z - TX0) * 256
    py = lambda lat: ((1 - np.log(np.tan(np.radians(lat)) + 1 / np.cos(np.radians(lat))) / math.pi) / 2 * Z - TY0) * 256
    return E, sea, px, py


def draw_relief(ax, E, sea, vmax=400):
    """標高を灰色の濃淡(高いほど濃い)、海を薄い青で描き、50・100・200 m の等高線を引く"""
    land = np.where(sea, np.nan, np.nan_to_num(E, nan=0))
    ax.imshow(np.where(sea, 1.0, np.nan), cmap='Blues', vmin=0, vmax=4, extent=(0, E.shape[1], E.shape[0], 0))
    im = ax.imshow(land, cmap='Greys', vmin=-80, vmax=vmax, extent=(0, E.shape[1], E.shape[0], 0))
    cs = ax.contour(np.arange(E.shape[1]), np.arange(E.shape[0]), np.where(sea, -1, np.nan_to_num(E, nan=0)), levels=[50, 100, 200],
                    colors=['#b08850', '#8c6a3c', '#5e4524'], linewidths=[0.5, 0.7, 0.9])
    return im, cs
