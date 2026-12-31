"""暖気側の向きの条件(試し、2026-12-31。No.23 で等温線が U の字に回り込んだこと)。黒 = 今の線、赤 = そのうち暖気側が海と反対を向く部分(南風の線なら北側、東風の線なら西側が暖かい)、橙 = その部分を使わずに選び直した線。青 = 風の境目、点と数字 = 観測点の気温。
使い方: python3 explain_warm_side.py <hourly.pkl> <地点.csv> <今の data> <試しの data> <viewer> <出力png> <日時> …"""
import sys, pickle
HP, SPT, D, D2, VW, OUT = sys.argv[1:7]
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
import kanto_grid as K, kanto_front_line as FL
from kanto_common import load_stations
from kanto_grid_cells_gsi import tile_xy, merc, LON0, LAT1
plt.rcParams['font.family'] = 'IPAGothic'; P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = K.station_xy(S, N); mask = K.make_mask(xy); PK, PN = FL.picks(D), FL.picks(D2); EV = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end'])
img = plt.imread(f'{VW}/map.jpg'); a, b = tile_xy(LON0, LAT1); a, b = int(a), int(b); px = lambda lo, la: [(m - o) * 256 for m, o in zip(merc(lo, la), (a, b))]; lon = lambda x: x / K.KX + 140; lat = lambda y: y / K.KY + 36
GX, GY = px(*np.meshgrid(K.LON, K.LAT)); sx, sy = px(np.array([S[n][1] for n in N]), np.array([S[n][0] for n in N])); W = lambda w: [pe.Stroke(linewidth=w, foreground='w'), pe.Normal()]; TS = [pd.Timestamp(t) for t in sys.argv[7:]]; F, ax = plt.subplots(1, len(TS), figsize=(6.4 * len(TS), 7.2)); HOLE = FL.HOLE
def cand(p, k, side):
    """等温線 k = (温度, 緯度, 経度)を引き直す。side = 暖気側の向きの条件を入れるか"""
    ok = FL.border; T, c = p['T'], k[0]; o = []
    for q in FL.contour(T, c, FL.L_MIN, p['f']):
        r = q[:, ::-1]; x, y = p['fv'].nx(r), p['fv'].ny(r); d = np.gradient(q, axis=0); n = np.c_[-d[:, 1], d[:, 0]] / np.hypot(*d.T)[:, None]; n = n * np.sign(np.nansum(n[:, 0] * x + n[:, 1] * y))
        for ty, e in (('南', p['fv']), ('東', p['fu'])):
            sea = n[:, 1] < 0 if ty == '南' else n[:, 0] > 0; on = ok(q, n, FL.RI(FL.AX, e.W, bounds_error=False))
            o += [(q[i:j], sea[i:j], ty) for i, j in FL.spans(FL.bridge(q, on & sea if side else on)) if FL.length(q[i:j]) >= FL.L_MIN]
    return min(o, key=lambda m: abs(m[0][:, 1].mean() / K.KY + 36 - k[1]) + abs(m[0][:, 0].mean() / K.KX + 140 - k[2]))
for t, x in zip(TS, np.atleast_1d(ax)):
    g = lambda c: np.array([P[n][c].get(t, np.nan) for n in N], float); T, w, d = g('temp'), g('ws'), np.radians(g('wd')); V, U = np.where(w == 0, 0, -w * np.cos(d)), np.where(w == 0, 0, -w * np.sin(d)); p = FL.prepare(*[K.interp(xy, z, mask) for z in (T, V, U)])
    q, sea, ty = cand(p, PK[t], False); e = EV[(EV.start <= t) & (EV.end >= t)].event; x.imshow(img, alpha=.45); x.contour(GX, GY, p['T'], levels=np.arange(-10, 30), colors='0.45', linewidths=.7); x.contour(GX, GY, (p['fv'] if ty == '南' else p['fu']).W, levels=[FL.W_LV], colors='#1D5FC4', linewidths=2.5)
    if t in PN: z = cand(p, PN[t], True)[0]; x.plot(*px(lon(z[:, 0]), lat(z[:, 1])), color='#F0A030', lw=13, zorder=4, solid_capstyle='round')
    x.plot(*px(lon(q[:, 0]), lat(q[:, 1])), color='k', lw=4.5, zorder=5)
    for i, j in FL.spans(~sea): j = min(j + 1, len(q)); x.plot(*px(lon(q[i:j, 0]), lat(q[i:j, 1])), color='#D01C1C', lw=6, zorder=6)
    x0, y0 = px(138.9, 36.8); x1, y1 = px(141.0, 34.85); x.quiver(sx, sy, U, V, color='#14213D', scale=130, width=.004, zorder=7); k = np.isfinite(T) & (sx > x0) & (sx < x1 - 12) & (sy > y0 + 12) & (sy < y1); x.scatter(sx[k], sy[k], c=T[k], cmap='RdYlBu_r', vmin=np.nanpercentile(T, 3), vmax=np.nanpercentile(T, 97), s=42, edgecolor='k', lw=.6, zorder=8); [x.annotate(f'{v:.1f}', (i, j), xytext=(5, 4), textcoords='offset points', fontsize=12, zorder=9, path_effects=W(3)) for i, j, v in zip(sx[k], sy[k], T[k])]
    x.set_xlim(x0, x1); x.set_ylim(y1, y0); x.set_axis_off(); x.set_title(f'No.{int(e.iloc[0])}  {t.year}年{t.month}月{t.day}日 {t.hour}時', fontsize=17); print(t, PK[t], PN.get(t), round(FL.length(q)))
F.legend(handles=[Line2D([], [], color='k', lw=4.5, label='今の線'), Line2D([], [], color='#D01C1C', lw=6, label='今の線のうち、暖気側が海と反対を向く部分'), Line2D([], [], color='#F0A030', lw=13, label='試し(その部分を使わない)'), Line2D([], [], color='#1D5FC4', lw=2.5, label='風の境目(1 m/s)')], loc='lower center', ncol=4, fontsize=15, frameon=False)
F.text(.995, .003, '背景: 地理院タイル(淡色地図)', ha='right', fontsize=9, color='.4'); F.tight_layout(rect=(0, .06, 1, .94)); F.savefig(OUT, dpi=110)
