"""内陸の標高の高い地点を使わない案の説明図: 同じ時刻の、今の決め方(全地点)と案(標高 80 m 未満の地点)で数える組。緯度で区切る案(北緯36.5度より南)との比べも描く(T2 を「緯度」にする)。
使い方: python3 explain_plain_station.py <kanto_plain_station_test.py と同じ6つの引数> <viewer> <標高タイル> <出力png> <内陸の例の時刻> <CAD の例の時刻>"""
import sys
VW, DEM, OUT, T1, T2 = sys.argv[7:12]; sys.argv = sys.argv[:7]
from kanto_plain_station_test import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from kanto_dem import load_dem
plt.rcParams['font.family'] = 'IPAGothic'; H = 80; E_, sea_, px, py = load_dem(VW, DEM); W = [pe.Stroke(linewidth=4, foreground='w'), pe.Normal()]
fig, ax = plt.subplots(1, 3, figsize=(21, 10))
KEEP = lambda n, z: ALT[n] < z if z > 50 else St[n][0] < z
for a, (tt, z, t) in zip(ax, (('No.1 今', 999, T1), ('案A 標高80 m未満', H, T1), ('案B 北緯36.5度より南', 36.5, T1)) if T2 == '緯度' else (('No.1 今', 999, T1), (f'No.1 案(標高{H} m未満だけ)', H, T1), (f'CAD の例 案(標高{H} m未満だけ)', H, T2))):
    t = pd.DatetimeIndex([t]); N = [n for n in ALL if KEEP(n, z)]; X_, A, B, m, h, c = count(N, t); m = m[0]; X, Y = np.array([px(St[n][1]) for n in N]), np.array([py(St[n][0]) for n in N]); g = lambda k: np.array([P[n][k].get(t[0], np.nan) for n in N], float); T, ws, wd = g('temp'), g('ws'), np.nan_to_num(np.radians(g('wd')))
    a.imshow(sea_.astype(float), cmap=ListedColormap(['#F6F4EE', '#D3E4F2']), extent=(0, E_.shape[1], E_.shape[0], 0), interpolation='nearest'); seg = lambda q: [[(X[x], Y[x]), (X[y], Y[y])] for x, y in zip(A[q], B[q])]; a.add_collection(LineCollection(seg(~m), colors='#B4BCC6', lw=1, zorder=2)); a.add_collection(LineCollection(seg(m), colors='#C8321E', lw=5, zorder=3))
    o = [n for n in ALL if not KEEP(n, z)]; a.scatter([px(St[n][1]) for n in o], [py(St[n][0]) for n in o], marker='x', color='#888', s=60, zorder=4)
    a.scatter(X, Y, c=T, cmap='RdYlBu_r', vmin=-4, vmax=14, s=85, edgecolor='k', lw=.8, zorder=5); a.quiver(X, Y, -ws * np.sin(wd), -ws * np.cos(wd), scale=75, width=.005, color='#1F4E9E', zorder=6)
    L = {'大子', '大田原', '鳩山', '常陸大宮', '那須烏山', '銚子', '香取', '横芝光', '館山', '熊谷', '勝浦'}
    for x, y, v, n in zip(X, Y, T, N): a.annotate(f'{n}\n{v:.1f}' if n in L else f'{v:.0f}', (x, y), xytext=(7, 4), textcoords='offset points', fontsize=12.5, zorder=7, path_effects=W)
    if z < 50: a.axhline(py(z), color='#555', ls=(0, (4, 3)), lw=1.5, zorder=3)
    a.set_title(f'{tt}\n{t[0]:%Y-%m-%d %H}時: {int(m.sum())}組', fontsize=19); a.set_xlim(px(138.85), px(141.05)); a.set_ylim(min(py(34.87), E_.shape[0]), max(py(37.0), 0)); a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([])
fig.tight_layout(); fig.savefig(OUT, dpi=75, bbox_inches='tight'); print(OUT)
