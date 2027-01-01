"""風の不連続の決め方の説明図: 同じ時刻の、今の決め方と「寄逆」(ぶつかるか、反対向きに低気圧性にすれ違う)で数える組。kanto_wind_direction_test.py の続き。
使い方: python3 explain_wind_direction.py <hourly.pkl> <地点.csv> <data> <前の一覧> <C.pkl> <viewer> <標高タイル> <出力png> 時刻"""
import sys
VW, DEM, OUT, TT = sys.argv[6:10]; sys.argv = sys.argv[:6]
from kanto_wind_direction_test import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from kanto_dem import load_dem
plt.rcParams['font.family'] = 'IPAGothic'
# 全期間の数字
G, A, B, xy = masks(ALL, I); nm = [n.split('（')[0] for n in ALL]; e = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); k = e[e.excluded.isna()]; on = np.zeros(len(I), bool)
for a, b in zip(k.start, k.end): on |= (I >= a) & (I <= b)
d = G['今'] & ~G['寄逆']; print('203事例の期間で数えた組のうち外れる', d[on].sum(), '/', G['今'][on].sum(), (d[on].sum() / G['今'][on].sum()).round(3)); s = pd.Series(d[on].sum(0)); print([(nm[A[i]], nm[B[i]], int(v), int(G['今'][on][:, i].sum())) for i, v in s.nlargest(12).items()])
q = w.values & (G['寄逆'].sum(1) >= 3); E = events(q, I, 6); z = k[[not ((E.start <= b) & (E.end >= a)).any() for a, b in zip(k.start, k.end)]]; print('外れる事例', len(z), z[['event', 'start', 'end', 'label']].to_string())
t = pd.Timestamp(TT); i = I.get_loc(t); E_, sea, px, py = load_dem(VW, DEM); X, Y = np.array([px(St[n][1]) for n in ALL]), np.array([py(St[n][0]) for n in ALL]); g = lambda c: np.array([P[n][c].get(t, np.nan) for n in ALL], float); T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); wd = np.nan_to_num(wd); W = [pe.Stroke(linewidth=4, foreground='w'), pe.Normal()]
fig, ax = plt.subplots(1, 2, figsize=(15, 9))
for a, m, tt in zip(ax, ('今', '寄逆'), ('今の決め方', '案(ぶつかるか、反対向きにすれ違う)')):
    c = G[m][i]; o = G['今'][i] & ~c; a.imshow(sea.astype(float), cmap=ListedColormap(['#F6F4EE', '#D3E4F2']), extent=(0, E_.shape[1], E_.shape[0], 0), interpolation='nearest'); seg = lambda q: [[(X[x], Y[x]), (X[y], Y[y])] for x, y in zip(A[q], B[q])]
    a.add_collection(LineCollection(seg(~c & ~o), colors='#B4BCC6', lw=1.1, zorder=2)); a.add_collection(LineCollection(seg(o), colors='#555', lw=3, ls=(0, (2, 1.5)), zorder=3)); a.add_collection(LineCollection(seg(c), colors='#C8321E', lw=5, zorder=3)); a.scatter(X, Y, c=T, cmap='RdYlBu_r', vmin=0, vmax=14, s=95, edgecolor='k', lw=.8, zorder=5); a.quiver(X, Y, -ws * np.sin(wd), -ws * np.cos(wd), scale=60, width=.0055, color='#1F4E9E', zorder=6)
    for x, y, v, n, u in zip(X, Y, T, nm, ws): a.annotate(f'{n} {u:.1f} m/s\n{v:.1f} ℃' if n in ('銚子', '鹿嶋', '香取', '館山', '鴨川', '坂畑') else f'{v:.0f}', (x, y), xytext=(7, -20 if n == '銚子' else 5), textcoords='offset points', fontsize=12.5, zorder=7, path_effects=W)
    a.set_title(f'{tt}: {int(c.sum())}組', fontsize=19); a.set_xlim(px(139.5), px(141.05)); a.set_ylim(min(py(34.87), E_.shape[0]), py(36.3)); a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([])
fig.savefig(OUT, dpi=90, bbox_inches='tight'); print(OUT)
