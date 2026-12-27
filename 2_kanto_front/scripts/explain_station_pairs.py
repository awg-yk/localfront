"""アメダス60地点を「〇 km 以内の2地点」で結ぶと、どう結ばれるかの地図(20・25・30 km)。引数 D をつけると、30 km 以内と「隣どうし」(ドロネー三角形分割の辺で40 km 以内)を並べる。引数 G をつけると、「隣どうし」と、そのうち間に別の地点がない組だけ(ガブリエル: 2地点を直径とする円の中に別の地点がない)を並べる。相手のない地点は赤い輪で囲む。検出には使わない。
使い方: python3 explain_station_pairs.py <hourly.pkl> <地点.csv> <viewer> <標高タイル> <出力.png> [D か G]"""
import sys, pickle
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.spatial import Delaunay
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
import kanto_grid as K
from kanto_common import load_stations
from kanto_dem import load_dem
A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); N = [n for n in S if n in A]; del A; xy = K.station_xy(S, N); E, sea, px, py = load_dem(sys.argv[3], sys.argv[4]); X, Y = np.array([px(S[n][1]) for n in N]), np.array([py(S[n][0]) for n in N])
I, J = np.triu_indices(len(N), 1); d = np.hypot(*(xy[I] - xy[J]).T); plt.rcParams.update({'font.family': 'IPAGothic', 'font.size': 15}); DEL = len(sys.argv) > 6; Q = ('D', 'G') if sys.argv[-1] == 'G' else (30, 'D') if DEL else (20, 25, 30); T = {tuple(sorted((int(t[a]), int(t[b])))) for t in Delaunay(xy).simplices for a, b in ((0, 1), (1, 2), (0, 2))}; M = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1)); gab = np.array([not any(M[i, k] ** 2 + M[j, k] ** 2 < M[i, j] ** 2 for k in range(len(xy)) if k not in (i, j)) for i, j in zip(I, J)]); near = (d <= 40) & np.array([(int(i), int(j)) in T for i, j in zip(I, J)]); fig, ax = plt.subplots(1, len(Q), figsize=(6 * len(Q) + .3 * DEL, 8.1)); fig.subplots_adjust(left=.008, right=.992, top=.87, bottom=.075, wspace=.03)
for a, r in zip(ax, Q):
    k = near if r == 'D' else gab if r == 'G' else d <= r; lone = np.setdiff1d(np.arange(len(N)), np.r_[I[k], J[k]]); a.imshow(sea.astype(float), cmap=ListedColormap(['#F6F4EE', '#D3E4F2']), extent=(0, E.shape[1], E.shape[0], 0), interpolation='nearest'); a.contour(np.where(sea, -1, np.nan_to_num(E, nan=0)), levels=[200], colors='#A69468', linewidths=.8)
    a.add_collection(LineCollection([[(X[i], Y[i]), (X[j], Y[j])] for i, j in zip(I[k], J[k])], colors='#2A6FB0', lw=2)); a.plot(X, Y, 'o', ms=6.5, color='#14213D', mec='white', mew=.8, zorder=3); a.plot(X[lone], Y[lone], 'o', ms=15, mfc='none', mec='#C1121F', mew=2.2, zorder=4)
    for i in lone: a.annotate(N[i], (X[i], Y[i]), xytext=(-10 if S[N[i]][1] > 140.5 else 10, 10), ha='right' if S[N[i]][1] > 140.5 else 'left', textcoords='offset points', color='#C1121F', fontsize=13, zorder=5)
    c = np.bincount(np.r_[I[k], J[k]], minlength=len(N)); print(r, '組', k.sum(), '相手なし', [N[i] for i in lone], '1地点あたりの本数 中央値', np.median(c), '最大', N[c.argmax()], c.max()); a.set_title((f'隣どうしをすべて結ぶ: {k.sum()}組' if r == 'D' else f'間に別の地点がない組だけ: {k.sum()}組' if r == 'G' else f'{r} km 以内: {k.sum()}組'), loc='left', fontsize=20, color='#14213D', pad=8); a.set_xlim(px(138.7), px(140.95)); a.set_ylim(min(py(34.85), E.shape[0]), py(36.95)); a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]
fig.text(.008, .955, 'アメダス60地点の結び方の比べ' if DEL else 'アメダス60地点を「〇 km 以内」で結んだとき', fontsize=22, color='#14213D'); h = [plt.Line2D([], [], color='#2A6FB0', lw=2, marker='o', mfc='#14213D', mec='white', ms=7, label='結ばれた2地点'), plt.Line2D([], [], ls='', marker='o', ms=13, mfc='none', mec='#C1121F', mew=2.2, label='相手のない地点'), plt.Line2D([], [], color='#A69468', lw=1.2, label='標高200 m')]; fig.legend(handles=h, loc='lower left', ncol=3, frameon=False, bbox_to_anchor=(0, 0)); fig.savefig(sys.argv[5], dpi=100, facecolor='white')
