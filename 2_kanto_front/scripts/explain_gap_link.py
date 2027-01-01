"""条件②のつなぎ方の案「組の真ん中どうしが40 km 以内なら、つながっているとみなす」を、今のつなぎ方(同じ地点を使う組だけ)と比べる図(2027-01-01)。
赤 = 今のつなぎ方で一番長いつながり、橙 = 案で新しく加わる組、灰 = 数える組だがどちらにも入らない、黒 = 不連続線の候補(温度傾度の合計が最大。②とは別に計算)
使い方: python3 explain_gap_link.py <hourly.pkl> <地点.csv> <data> <前の294事例の data> <C.pkl> <viewer> <標高タイル> <出力png> <時刻> …"""
import sys, pickle
VW, DEM, OUT, TS = *sys.argv[6:9], sys.argv[9:]; sys.argv = sys.argv[:6] + ['']
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.colors import ListedColormap
import kanto_gap_link_test as G, kanto_grid as K
from kanto_dem import load_dem
plt.rcParams['font.family'] = 'IPAGothic'; C = pickle.load(open(G.CP, 'rb')); E, sea, px, py = load_dem(VW, DEM); X, Y = np.array([px(G.S[n][1]) for n in G.N]), np.array([py(G.S[n][0]) for n in G.N]); wh = [pe.Stroke(linewidth=3, foreground='w'), pe.Normal()]
fig, ax = plt.subplots(2, 2, figsize=(11, 12.6)); MX, MY = (X[G.A] + X[G.B]) / 2, (Y[G.A] + Y[G.B]) / 2
for a, t in zip(ax.flat, TS):
    i = G.I.get_loc(t); k = np.flatnonzero(G.ok[i]); s0, q0 = G.longest(k, k, G.JS); s1, q1 = G.longest(k, k, G.DM <= 40); a.imshow(sea.astype(float), cmap=ListedColormap(['#F6F4EE', '#D3E4F2']), extent=(0, E.shape[1], E.shape[0], 0), interpolation='nearest')
    for q in k: a.plot(X[[G.A[q], G.B[q]]], Y[[G.A[q], G.B[q]]], color='#C8102E' if q in q0 and q in q1 else '#F28C28' if q in q1 else '#8A8F98', lw=5, zorder=3, solid_capstyle='round')
    if C[i]: L = np.asarray(max(C[i], key=lambda z: z['w'])['q'], float); a.plot(px(L[:, 0] / K.KX + 140), py(L[:, 1] / K.KY + 36), color='k', lw=3, zorder=4, path_effects=[pe.Stroke(linewidth=5.5, foreground='w'), pe.Normal()])
    a.scatter(X, Y, c=G.T[i], cmap='RdYlBu_r', s=45, edgecolor='k', lw=.6, zorder=5)
    for x, y, v in zip(X, Y, G.T[i]):
        if v == v: a.annotate(f'{v:.0f}', (x, y), xytext=(5, 4), textcoords='offset points', fontsize=10, zorder=6, path_effects=wh)
    z = np.unravel_index(G.DM[np.ix_(q1, q1)].argmax(), (len(q1),) * 2); e = q1[list(z)]; a.plot(MX[e], MY[e], color='#333', ls=(0, (4, 3)), lw=1.8, zorder=4.5); a.set_title(f'{pd.Timestamp(t):%Y-%m-%d %H}時   今 {s0:.0f} km → 案 {s1:.0f} km', fontsize=16); a.set_xlim(px(138.85), px(141.0)); a.set_ylim(min(py(34.85), E.shape[0]), py(36.95)); a.set_axis_off(); a.set_aspect('equal')
fig.subplots_adjust(0, .03, 1, .97, .02, .05); [fig.text(x, .008, s, color=c, fontsize=14, ha='center') for x, s, c in ((.17, '赤: 今のつなぎ方の組', '#C8102E'), (.42, '橙: 案で加わる組', '#D9731A'), (.64, '灰: 入らない組', '#6b7078'), (.85, '黒: 不連続線', 'k'))]; fig.savefig(OUT, dpi=100, facecolor='w')
