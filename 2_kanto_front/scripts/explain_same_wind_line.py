"""今の線と、風の見方を②とそろえた線(試し、kanto_same_wind_line_test.py の「途切れ40 km、海の側あり、必ず横切る = ②の組、選び方 傾度」)を見比べる図(2027-01-02)
使い方: python3 explain_same_wind_line.py <hourly.pkl> <地点.csv> <data> <same_wind_line_test の出力.pkl> <出力png>"""
import sys, pickle
HP, SPT, D, IP, OUT = sys.argv[1:6]; sys.argv = ['x', '', '', '', '', 'D']
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patheffects as PE
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_pair_count as PC, kanto_profile_runs as PR, kanto_front_line as FL
from kanto_common import load_stations
plt.rcParams['font.family'] = 'IPAGothic'; Z, A, ALL = pickle.load(open(IP, 'rb')); S_ = ALL[(40, 1, 1), '傾度']; H = PR.flags(D).index; P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = np.asarray(K.station_xy(S, N), float); mask = K.make_mask(xy); g = lambda k: np.array([P[n][k][~P[n].index.duplicated()].reindex(H).values for n in N], float).T; T, ws, wd = g('temp'), g('ws'), np.radians(g('wd'))
V, U = np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd)); _, _, ok, h, c = PC.counted(T, V, U, xy, *PC.net(S, N, xy)); Z['i'] = [H.get_loc(t) for t in Z.t]; fig, ax = plt.subplots(2, 3, figsize=(17, 13.2)); W = [PE.withStroke(linewidth=3, foreground='w')]
def far(m, j, i): return int((cKDTree(m['q']).query((xy[h[i, j]] + xy[c[i, j]]) / 2)[0] > 20).sum())
for a, ev in zip(ax.flat, (1, 113, 219, 137, 9, 5)):
    y = Z[(Z.ev == ev) & Z.i.isin(A) & Z.i.isin(S_)]; i = int(y.assign(d=[far(A[k], np.flatnonzero(ok[k]), k) for k in y.i]).sort_values(['d', 'n']).i.iloc[-1]) if ev != 1 else H.get_loc(pd.Timestamp('2009-11-04 22:00')); j = np.flatnonzero(ok[i]); F = FL.smooth(K.interp(xy, T[i], mask), FL.SIG)
    a.contourf(K.GX, K.GY, F, levels=np.arange(-10, 26, 1), cmap='RdYlBu_r', alpha=.55); cs = a.contour(K.GX, K.GY, F, levels=np.arange(-10, 26, 2), colors='#7b8591', linewidths=.8); a.clabel(cs, fontsize=11, fmt='%d')
    for k in j: a.plot(*zip(xy[h[i, k]], xy[c[i, k]]), color='#C8321F', lw=3.2, zorder=4, label='②で数えた組' if k == j[0] else None)
    a.plot(*A[i]['q'].T, color='k', lw=4, zorder=5, label='今の線'); a.plot(*S_[i]['q'].T, color='#1B7F3B', lw=4, ls=(0, (2.2, 1.1)), zorder=6, label='②と同じ風で引いた線(試し)')
    a.quiver(*xy.T, U[i], V[i], angles='xy', scale_units='xy', scale=.33, width=.004, color='#1F4E79', zorder=7)
    for (p, q), t, n in zip(xy, T[i], N):
        if np.isfinite(t): a.annotate(f'{t:.0f}', (p, q), xytext=(4, 3), textcoords='offset points', fontsize=10, path_effects=W, zorder=8)
    a.set_title(f'No.{ev}  {H[i]:%Y-%m-%d %H}時\n20 kmより離れた組: 今 {far(A[i], j, i)} → 試し {far(S_[i], j, i)}(全{len(j)}組)', fontsize=16); a.set_aspect('equal'); a.set_xlim(xy[:, 0].min() - 8, xy[:, 0].max() + 12); a.set_ylim(xy[:, 1].min() - 8, 62); a.set_xticks([]); a.set_yticks([])
fig.legend(*ax[0, 0].get_legend_handles_labels(), loc='lower center', ncol=3, fontsize=17, frameon=False); fig.tight_layout(rect=(0, .04, 1, 1), h_pad=2); fig.savefig(OUT, dpi=95, facecolor='white')
