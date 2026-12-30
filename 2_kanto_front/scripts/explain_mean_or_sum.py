"""等温線を選ぶときに、線に沿った温度傾度の「平均」が一番大きいもの(今の決め方)と、「合計」(平均 × 長さ)が一番大きいものを比べる図(試し、2026-12-30。No.16 2010-03-21 0〜3時)。黒 = 平均、橙 = 合計、青 = 風の境目(南風成分 1 m/s)、点 = 観測点の気温。この図の線は時刻ごとに選んだもの(No.16 のこの4時刻では、前後とのつながりを入れて選んだ線と同じ温度)。
使い方: python3 explain_mean_or_sum.py <hourly.pkl> <地点.csv> <data> <viewer> <出力png>"""
import sys, pickle
HP, SPT, D, VW, OUT = sys.argv[1:6]
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
import kanto_grid as K, kanto_front_line as FL
from kanto_common import load_stations
from kanto_grid_cells_gsi import tile_xy, merc, LON0, LAT1
plt.rcParams['font.family'] = 'IPAGothic'; P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = K.station_xy(S, N); mask = K.make_mask(xy); PK = FL.picks(D)
img = plt.imread(f'{VW}/map.jpg'); a, b = tile_xy(LON0, LAT1); a, b = int(a), int(b); px = lambda lo, la: [(m - o) * 256 for m, o in zip(merc(lo, la), (a, b))]; lon = lambda x: x / K.KX + 140; lat = lambda y: y / K.KY + 36
GX, GY = px(*np.meshgrid(K.LON, K.LAT)); sx, sy = px(np.array([S[n][1] for n in N]), np.array([S[n][0] for n in N])); W = lambda w: [pe.Stroke(linewidth=w, foreground='w'), pe.Normal()]; F, ax = plt.subplots(2, 2, figsize=(13, 12.6))
for t, x in zip(pd.date_range('2010-03-21 00:00', periods=4, freq='1h'), ax.flat):
    g = lambda c: np.array([P[n][c].get(t, np.nan) for n in N], float); T, w, d = g('temp'), g('ws'), np.radians(g('wd')); V, U = np.where(w == 0, 0, -w * np.cos(d)), np.where(w == 0, 0, -w * np.sin(d)); G = [K.interp(xy, z, mask) for z in (T, V, U)]; p = FL.prepare(*G); C = FL.candidates(p); L = FL.lines(*G, pick=PK[t])[0]; Q = max(C, key=lambda m: m['G'] * m['len']); print(t, '平均', L['c'], round(L['len']), round(L['G'] / 10, 1), ' 合計', Q['c'], round(Q['len']), round(Q['G'] / 10, 1))
    x.imshow(img, alpha=.45); x.contour(GX, GY, p['T'], levels=np.arange(0, 30), colors='0.45', linewidths=.7); x.contour(GX, GY, p['fv'].W, levels=[FL.W_LV], colors='#1D5FC4', linewidths=3.5)
    x.plot(*px(lon(Q['xy'][:, 0]), lat(Q['xy'][:, 1])), color='#E06C00', lw=5, zorder=5, path_effects=W(8)); x.plot(*px(lon(L['xy'][:, 0]), lat(L['xy'][:, 1])), color='k', lw=5, zorder=5, path_effects=W(8))
    x.quiver(sx, sy, U, V, color='#14213D', scale=130, width=.004, zorder=6); k = np.isfinite(T); x.scatter(sx[k], sy[k], c=T[k], cmap='RdYlBu_r', vmin=6, vmax=22, s=45, edgecolor='k', lw=.6, zorder=7); [x.annotate(f'{v:.0f}', (i, j), xytext=(5, 4), textcoords='offset points', fontsize=12, zorder=8, path_effects=W(3)) for i, j, v in zip(sx[k], sy[k], T[k])]
    (x0, x1), (y1, y0) = zip(px(138.9, 36.9), px(141.0, 35.3)); x0, y0 = px(138.9, 36.9); x1, y1 = px(141.0, 35.3); x.set_xlim(x0, x1); x.set_ylim(y1, y0); x.set_axis_off(); x.set_title(f'{t.month}月{t.day}日 {t.hour}時   黒 {L["c"]} ℃ / 橙 {Q["c"]} ℃', fontsize=17)
F.legend(handles=[Line2D([], [], color='k', lw=5, label='今の線(温度傾度の平均が最大)'), Line2D([], [], color='#E06C00', lw=5, label='試し(平均 × 長さ が最大)'), Line2D([], [], color='#1D5FC4', lw=3.5, label='風の境目(南風 1 m/s)')], loc='lower center', ncol=3, fontsize=16, frameon=False)
F.text(.995, .003, '背景: 地理院タイル(淡色地図)', ha='right', fontsize=9, color='.4'); F.tight_layout(rect=(0, .045, 1, 1)); F.savefig(OUT, dpi=110)
