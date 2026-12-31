"""藤部 (1992) の条件で「通過」となった地点と、今の引き方の線を重ねる図(2026-12-31)。黒 = その時刻の線、灰 = 1時間前の線、赤丸 = この1時間に暖かい空気が通過した地点(1時間の気温の変化、平野の平均からの差)、矢印 = 風。各候補の、通過が一番多い時刻。
使い方: python3 explain_fujibe_line.py <hourly.pkl> <地点.csv> <data> <viewer> <出力png> <候補の初め>=<見出し> …"""
import sys, pickle
HP, SPT, D, VW, OUT = sys.argv[1:6]
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
import kanto_grid as K, kanto_front_line as FL
from kanto_common import load_stations
from kanto_grid_cells_gsi import tile_xy, merc, LON0, LAT1
plt.rcParams['font.family'] = 'IPAGothic'; P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = K.station_xy(S, N); mask = K.make_mask(xy); PK = FL.picks(D); C = pd.read_csv(f'{D}/fujibe_line_check.csv', parse_dates=['start', 'end']); Q = pd.read_csv(f'{D}/fujibe_passages.csv', parse_dates=['t'])
img = plt.imread(f'{VW}/map.jpg'); a, b = tile_xy(LON0, LAT1); a, b = int(a), int(b); px = lambda lo, la: [(m - o) * 256 for m, o in zip(merc(lo, la), (a, b))]; lon = lambda x: x / K.KX + 140; lat = lambda y: y / K.KY + 36; W = [pe.Stroke(linewidth=3.5, foreground='w'), pe.Normal()]
sx, sy = px(np.array([S[n][1] for n in N]), np.array([S[n][0] for n in N])); A = [s.split('=') for s in sys.argv[6:]]; F, ax = plt.subplots(1, len(A), figsize=(5.6 * len(A), 7.2)); (x0, y0), (x1, y1) = px(138.9, 36.8), px(141.0, 34.85)
for (s, ti), x in zip(A, ax):
    c = C[(C.start == pd.Timestamp(s)) & (C.sign > 0)].iloc[0]; q = Q[(Q.sign == 1) & (Q.t >= c.start) & (Q.t <= c.end)]; t = q.t.value_counts().idxmax(); q = q[q.t == t].set_index('station').dT; x.imshow(img, alpha=.45)
    for h, co, w in ((t - pd.Timedelta('1h'), '#8a8a8a', 3.5), (t, 'k', 4.5)):
        g = lambda k: np.array([P[n][k].get(h, np.nan) for n in N], float); T, ws, d = g('temp'), g('ws'), np.radians(g('wd')); V, U = np.where(ws == 0, 0, -ws * np.cos(d)), np.where(ws == 0, 0, -ws * np.sin(d)); L = FL.lines(*(K.interp(xy, z, mask) for z in (T, V, U)), pick=PK.get(h))
        if L: p = L[0]['xy']; x.plot(*px(lon(p[:, 0]), lat(p[:, 1])), color=co, lw=w, zorder=4)
    x.quiver(sx, sy, U, V, color='#14213D', scale=130, width=.004, zorder=5); x.scatter(sx, sy, s=10, c='#14213D', zorder=6)
    for n, v in q.items():
        if n in N and px(*S[n][1::-1])[1] > y0 + 14: i = N.index(n); x.scatter(sx[i], sy[i], s=95, c='#D01C1C', edgecolor='w', zorder=7); x.annotate(f'+{v:.1f}', (sx[i], sy[i]), xytext=(7, 5), textcoords='offset points', fontsize=12, color='#A01010', zorder=8, path_effects=W)
    x.set_xlim(x0, x1); x.set_ylim(y1, y0); x.set_axis_off(); x.set_title(f'{ti}\n{t.year}年{t.month}月{t.day}日 {t.hour}時', fontsize=16); print(t, len(q), c.near, bool(L))
F.legend(handles=[Line2D([], [], color='k', lw=4.5, label='今の引き方の線'), Line2D([], [], color='#8a8a8a', lw=3.5, label='1時間前の線'), Line2D([], [], color='#D01C1C', marker='o', ls='', ms=10, label='藤部の条件で暖気が通過した地点(1時間の気温の変化、℃)')], loc='lower center', ncol=3, fontsize=15, frameon=False)
F.text(.995, .003, '背景: 地理院タイル(淡色地図)', ha='right', fontsize=9, color='.4'); F.tight_layout(rect=(0, .06, 1, .9)); F.savefig(OUT, dpi=110)
