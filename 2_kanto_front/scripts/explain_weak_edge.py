"""条件②のつなぎ方の案「気温差が2 ℃未満の辺は、不連続線が横切れない切れ目とみなす」の図(2027-01-01、ユーザーの考えから)。
赤 = 5 ℃以上の組(長さを測るのに使う)、桃 = つなぐだけの組(2〜5 ℃)、灰 = つながりに入らない5 ℃以上の組、細い青緑 = 2 ℃未満の辺(切れ目)、黒 = 不連続線の候補(②とは別に計算)
使い方: python3 explain_weak_edge.py <hourly.pkl> <地点.csv> <C.pkl> <viewer> <標高タイル> <出力png> <時刻> …"""
import sys, pickle
HP, SPT, CP, VW, DEM, OUT, TS = *sys.argv[1:7], sys.argv[7:]; sys.argv = ['x'] + [''] * 6
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.colors import ListedColormap
import kanto_weak_edge_test as X, kanto_grid as K; G = X.G
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from kanto_common import load_stations
from kanto_dem import load_dem
plt.rcParams['font.family'] = 'IPAGothic'; P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; I0 = P['銚子'].index[~P['銚子'].index.duplicated()]; C = pickle.load(open(CP, 'rb')); from kanto_profile_runs import flags; H = flags('../data').index; h = pd.DatetimeIndex(TS)
W = G.Net(*[np.array([P[n][~P[n].index.duplicated()][k].reindex(h).values for n in N], float).T for k in ('temp', 'ws', 'wd')], np.asarray(K.station_xy(S, N), float)); E, sea, px, py = load_dem(VW, DEM); X, Y = np.array([px(S[n][1]) for n in N]), np.array([py(S[n][0]) for n in N]); wh = [pe.Stroke(linewidth=3, foreground='w'), pe.Normal()]
fig, ax = plt.subplots(2, 2, figsize=(11, 12.6)); MX, MY = (X[W.A] + X[W.B]) / 2, (Y[W.A] + Y[W.B]) / 2
for i, (a, t) in enumerate(zip(ax.flat, h)):
    s0, _ = W.rule(i, '共'); s1, q1 = W.rule(i, '角風2'); b = np.flatnonzero(W.ok0[i] | (W.bd[i] & (np.nan_to_num(W.q[i], nan=-1).round(3) >= 2))); w = W.w[i][b]; hh, cc = np.where(w, W.A[b], W.B[b]), np.where(w, W.B[b], W.A[b]); l = connected_components(coo_matrix(W.JT[np.ix_(b, b)] & ((hh[:, None] == hh) | (cc[:, None] == cc))), directed=False)[1]; u = l[np.searchsorted(b, q1[0])]; a.imshow(sea.astype(float), cmap=ListedColormap(['#F6F4EE', '#D3E4F2']), extent=(0, E.shape[1], E.shape[0], 0), interpolation='nearest')
    for q in np.flatnonzero(W.q[i] < 2): a.plot(X[[W.A[q], W.B[q]]], Y[[W.A[q], W.B[q]]], color='#7FB8B0', lw=1.1, zorder=2)
    for q in np.unique(np.r_[b[l == u], np.flatnonzero(W.ok[i])]): five = W.ok[i][q]; a.plot(X[[W.A[q], W.B[q]]], Y[[W.A[q], W.B[q]]], color=('#C8102E' if q in q1 else '#8A8F98') if five else '#F0A3AE', lw=5 if five else 2.6, zorder=3 if five else 2.5, solid_capstyle='round')
    L = C[H.get_loc(t)]
    if L: L = np.asarray(max(L, key=lambda z: z['w'])['q'], float); a.plot(px(L[:, 0] / K.KX + 140), py(L[:, 1] / K.KY + 36), color='k', lw=3, zorder=4, path_effects=[pe.Stroke(linewidth=5.5, foreground='w'), pe.Normal()])
    a.scatter(X, Y, c=W.T[i], cmap='RdYlBu_r', s=45, edgecolor='k', lw=.6, zorder=5); sp = np.hypot(W.U[i], W.V[i]); a.quiver(X, Y, W.U[i], W.V[i], scale=90, width=.0035, color='#333', zorder=4.8)
    for x, y, v in zip(X, Y, W.T[i]):
        if v == v: a.annotate(f'{v:.0f}', (x, y), xytext=(5, 4), textcoords='offset points', fontsize=10, zorder=6, path_effects=wh)
    a.set_title(f'{t:%Y-%m-%d %H}時   今 {s0:.0f} km → 案 {s1:.0f} km', fontsize=16); a.set_xlim(px(138.85), px(141.0)); a.set_ylim(min(py(34.85), E.shape[0]), py(36.95)); a.set_axis_off(); a.set_aspect('equal')
fig.subplots_adjust(0, .03, 1, .97, .02, .05); [fig.text(x, .008, s, color=c, fontsize=13, ha='center') for x, s, c in ((.11, '赤: 5 ℃以上', '#C8102E'), (.31, '桃: つなぐ組(2〜5 ℃)', '#C25A6A'), (.53, '細線: 2 ℃未満(切れ目)', '#2F7F76'), (.75, '灰: つながらない5 ℃以上', '#6b7078'), (.93, '黒: 不連続線', 'k'))]; fig.savefig(OUT, dpi=100, facecolor='w')
