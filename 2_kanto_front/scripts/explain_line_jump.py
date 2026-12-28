"""前線ライン(線に沿った前線形成関数の合計が一番大きい等温線)が、合計の近い等温線どうしの入れかわりで飛ぶ例(2026-12-28)。続く3時刻の地図。黒 = 選ばれた線、灰 = 前の時刻に選ばれた線、橙の破線 = その時刻にもある、前の線に近い(8 km 以内)等温線のうち合計が一番大きいもの。
使い方: python3 explain_line_jump.py <hourly.pkl> <地点.csv> <viewer> <標高タイル> <出力.png> <事例番号> <1つ目の時刻>"""
import sys, pickle
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.colors import ListedColormap
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_front_line as FL
from kanto_common import load_stations
from kanto_dem import load_dem
HP, SPT, VW, DEM, OUT, NO, T0 = sys.argv[1:8]; P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = K.station_xy(S, N); mask = K.make_mask(xy); g = lambda t, k: np.array([P[n][k].get(t, np.nan) for n in N], float)
Z, sea, px, py = load_dem(VW, DEM); PX, PY = np.array([px(S[n][1]) for n in N]), np.array([py(S[n][0]) for n in N]); plt.rcParams.update({'font.family': 'IPAGothic', 'font.size': 14}); st = [pe.Stroke(linewidth=4, foreground='w'), pe.Normal()]
fig, axs = plt.subplots(1, 3, figsize=(16.5, 8.2)); fig.subplots_adjust(left=.006, right=.994, top=.84, bottom=.075, wspace=.03); X, Y = px(K.GX / K.KX + 140), py(K.GY / K.KY + 36); pv = None; total = lambda m: m['ff'] * m['len'] / 100
draw = lambda a, p, **k: a.plot(px(p[:, 0] / K.KX + 140), py(p[:, 1] / K.KY + 36), solid_capstyle='round', **k)
for a, t in zip(axs, pd.date_range(T0, periods=3, freq='h')):
    T = g(t, 'temp'); ws, wd = g(t, 'ws'), np.radians(g(t, 'wd')); V, U = -ws * np.cos(wd), -ws * np.sin(wd); V[ws == 0] = U[ws == 0] = 0; F, Vg, Ug = (K.interp(xy, z, mask) for z in (T, V, U)); m = FL.lines(F, Vg, Ug, 0.0)[0]; Q = FL.prepare(F, Vg, Ug); Ts = Q['T']; H = FL.frontogenesis(*(FL.smooth(z, FL.SIG) for z in (F, Vg, Ug)))
    a.imshow(sea.astype(float), cmap=ListedColormap(['#F6F4EE', '#D3E4F2']), extent=(0, Z.shape[1], Z.shape[0], 0), interpolation='nearest'); a.contourf(X, Y, H, levels=[0, 2, 5, 40], colors=['#E9E2F4', '#CBBBE4', '#A48BD0'], alpha=.75, zorder=1); a.contour(X, Y, Ts, levels=np.arange(-10, 25, 1), colors='#B9A48A', linewidths=.8, zorder=2)
    s = f'選んだ線 {m["c"]:.1f} ℃(合計 {total(m):.1f})'
    if pv is not None:
        draw(a, pv, color='#8A94A0', lw=5, zorder=3); q = [r for c in np.arange(np.ceil(np.nanmin(Ts) * 2) / 2, np.nanmax(Ts), .5) for r in FL.trace(Q, Ts - c, 0.0, FL.L_MIN, '南東', True, float(c)) if np.median(cKDTree(pv).query(r['xy'])[0]) <= 8]
        if q: r = max(q, key=total); print(t, m['c'], total(m), r['c'], total(r)); s += f'、前の線の近く {r["c"]:.1f} ℃({total(r):.1f})'; (draw(a, r['xy'], color='#E07A00', lw=4, ls=(0, (3, 2)), zorder=5) if r['c'] != m['c'] else None)
    draw(a, m['xy'], color='k', lw=5, zorder=4); pv = m['xy']
    for i in range(len(N)):
        if np.isfinite(T[i]) and 0 < PY[i]: a.text(PX[i], PY[i] - 6, f'{T[i]:.0f}', ha='center', va='bottom', fontsize=12, zorder=6, path_effects=st, clip_on=True)
    a.plot(PX, PY, 'o', ms=4, color='#5B6573', zorder=5); a.set_title(f'{t.month}月{t.day}日{t.hour}時\n{s}', loc='left', fontsize=15, color='#14213D'); a.set_xlim(px(138.8), px(140.98)); a.set_ylim(min(py(34.85), Z.shape[0]), py(36.95)); a.set_xticks([]); a.set_yticks([]); [q.set_visible(False) for q in a.spines.values()]
fig.text(.006, .945, f'前線ラインが1時間で飛ぶ例(No.{NO}、{pd.Timestamp(T0).year}年)', fontsize=23, color='#14213D'); fig.legend(handles=[plt.Line2D([], [], color='k', lw=5, label='選んだ線'), plt.Line2D([], [], color='#8A94A0', lw=5, label='1時間前の線'), plt.Line2D([], [], color='#E07A00', lw=4, ls=(0, (3, 2)), label='前の線に近い等温線(選ばれなかった)'), plt.Rectangle((0, 0), 1, 1, color='#CBBBE4', label='前線形成関数 > 0')], loc='lower left', ncol=4, frameon=False, fontsize=16, bbox_to_anchor=(0, 0)); fig.savefig(OUT, dpi=110, facecolor='white')
