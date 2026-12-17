"""事例ビューアの背景用に、標高の地図(viewer/map_relief.jpg)を作る。
viewer/map.jpg(地理院の淡色地図)と同じ範囲・同じ画素数(1792 × 2304)で、描き方は kanto_dem.draw_relief と同じ
(標高を灰色の濃淡、海を薄い青、50・100・200 m の等高線)。
ただし、上に気温の色を重ねるので、灰色は最も濃いところでも中くらいの灰色(Greys の0〜60%)にとどめる。
使い方: python3 make_viewer_relief.py <viewer フォルダ> <標高タイルのフォルダ>"""
import sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from kanto_dem import load_dem

VW, DEM = sys.argv[1], sys.argv[2]
E, sea, _, _ = load_dem(VW, DEM)
h, w = E.shape
fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
land = np.where(sea, np.nan, np.nan_to_num(E, nan=0))
greys = LinearSegmentedColormap.from_list('g60', plt.get_cmap('Greys')(np.linspace(0, 0.6, 256)))
ax.imshow(np.where(sea, 1.0, np.nan), cmap='Blues', vmin=0, vmax=4, extent=(0, w, h, 0), interpolation='nearest')
ax.imshow(land, cmap=greys, vmin=-80, vmax=400, extent=(0, w, h, 0), interpolation='nearest')
ax.contour(np.arange(w), np.arange(h), np.where(sea, -1, np.nan_to_num(E, nan=0)), levels=[50, 100, 200],
           colors=['#b08850', '#8c6a3c', '#5e4524'], linewidths=[0.8, 1.0, 1.2])
ax.set_xlim(0, w); ax.set_ylim(h, 0)
fig.savefig(f'{VW}/map_relief.jpg', dpi=100, pil_kwargs={'quality': 85})
print(w, h)
