"""東岸(鹿島灘側)で南西風のとき、前線形成関数が小さくなって線が切れることの説明図(2026-12-28、ユーザーの疑問)。
左 = 海からの風(2つの空気がぶつかる)、右 = 南西の風(前線に沿って吹く)。黒 = 今の不連続線、橙の点線 = 前線形成関数の条件を外したときだけ引ける線。色 = 気温、矢印 = 風
使い方: python3 explain_east_coast_wind.py <hourly.pkl> <stations.csv> <data> <viewer フォルダ> <出力 png> <左の時刻> <右の時刻>
"""
import sys, pickle, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; import matplotlib.patheffects as pe
plt.rcParams['font.family'] = 'IPAGothic'
from PIL import Image
import kanto_grid as K, kanto_front_line as FL
from kanto_profile_runs import threshold
from kanto_common import load_stations
from kanto_grid_cells_gsi import merc, tile_xy, LON0, LAT1

HP, SPT, D, VW, OUT, *TS = sys.argv[1:8]; A = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in A]; xy = K.station_xy(S, N); M = K.make_mask(xy); TH = threshold(D)
img = np.asarray(Image.open(f'{VW}/map_relief.jpg').convert('L')); x0, _ = tile_xy(LON0, LAT1); _, y0 = tile_xy(LON0, LAT1); tx0, ty0 = int(x0), int(y0)
def P(lon, lat): mx, my = merc(lon, lat); return (mx - tx0) * 256, (my - ty0) * 256
SX, SY = P(np.array([S[n][1] for n in N]), np.array([S[n][0] for n in N])); X, Y = P(*np.meshgrid(K.LON, K.LAT)); a0, b0 = P(139.25, 36.95); a1, b1 = P(140.98, 34.95)
fig, axs = plt.subplots(1, 2, figsize=(14.4, 9.6)); fig.subplots_adjust(.01, .09, .99, .92, .02)
for ax, t, head in zip(axs, map(pd.Timestamp, TS), ('東岸が海からの風: 空気がぶつかる', '東岸が南西の風: 線に沿って吹く')):
    g = lambda k: np.array([A[n][k].get(t, np.nan) for n in N], float); T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); V, U = -ws * np.cos(wd), -ws * np.sin(wd); V[ws == 0] = U[ws == 0] = 0; F, Vg, Ug = (K.interp(xy, z, M) for z in (T, V, U))
    FL.FMIN = 1.0; L = FL.lines(F, Vg, Ug, [TH], 50); FL.FMIN = -99; L0 = FL.lines(F, Vg, Ug, [TH], 50)
    ax.imshow(img, cmap='gray', alpha=.35); lo, hi = np.nanpercentile(T, [2, 98]); pm = ax.pcolormesh(X, Y, np.ma.masked_invalid(F), cmap='RdYlBu_r', vmin=lo, vmax=hi, shading='nearest', alpha=.6)
    line = lambda m: P(m['xy'][:, 0] / K.KX + 140, m['xy'][:, 1] / K.KY + 36)
    for m in L0: ax.plot(*line(m), color='#C2410C', lw=5, ls=(0, (1.6, 1)), zorder=5, path_effects=[pe.Stroke(linewidth=8, foreground='w'), pe.Normal()])
    for m in L: ax.plot(*line(m), color='k', lw=5, zorder=6)
    ok = np.isfinite(ws) & (ws > 0); q = ax.quiver(SX[ok], SY[ok], U[ok], V[ok], color='#12305C', scale=75, width=.0055, pivot='tail', zorder=7); ax.scatter(SX, SY, s=14, c='k', zorder=7)
    for n in ('北茨城', '日立', '鹿嶋', '銚子', '館山', '熊谷'):
        i = N.index(n); r = n in ('北茨城', '日立', '鹿嶋', '銚子'); ax.text(SX[i] + (10 if r else 0), SY[i] + 34, f'{n} {T[i]:.1f}℃\n{ws[i]:.1f} m/s', fontsize=13, ha='center' if not r else 'left', va='top', zorder=8, clip_on=True, path_effects=[pe.Stroke(linewidth=4, foreground='w'), pe.Normal()])
    ax.set_xlim(a0, a1 + 170); ax.set_ylim(b1, b0); ax.set_axis_off(); ax.set_title(f'{head}\n{t:%Y-%m-%d %H時}', fontsize=20); ax.quiverkey(q, .1, .04, 5, '5 m/s', coordinates='axes', labelpos='E', fontproperties=dict(size=14))
    print(t, 'now', [round(m['len']) for m in L], 'noF', [round(m['len']) for m in L0])
h = [plt.Line2D([], [], color='k', lw=5), plt.Line2D([], [], color='#C2410C', lw=5, ls=(0, (1.6, 1)))]
fig.legend(h, ['今の不連続線', '前線形成関数の条件を外したときだけ引ける線'], loc='lower center', ncol=2, fontsize=17, frameon=False); fig.savefig(OUT, dpi=110, facecolor='white')
