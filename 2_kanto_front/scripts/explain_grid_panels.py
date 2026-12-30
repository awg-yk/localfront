"""前線の見つけ方(格子法)の説明図。手順ごとの図と、それをまとめた1枚を作る(2023-12-15 21時JST = No.266 の途中、日本語ラベル)。線の引き方は検出と同じ kanto_front_line.py(2026-12-30 からの、風の境目と並ぶ等温線)。
  p1_stations.png   観測点の気温(60地点)
  p2_interp.png     0.05°格子に補間した気温と等温線
  p3_south.png      南風成分が 1 m/s 以上の範囲(橙)と、その縁 = 風の境目(青)、観測点の風
  p4_east.png       東風成分で見る例(別の事例: 2016-01-18 10時 = No.121、CADらしい局地前線)
  p5_gradient.png   等温線ごとの、温度傾度の合計(線に沿った平均 × 長さ)。風の境目と並び、5 ℃以上の組をはさむ等温線(候補)だけ。一番大きい等温線を選ぶ
  p6_line.png       選んだ等温線(黒)と風の境目(青)、線を横切る ±20 km の範囲(橙)、温度傾度(灰)
  まとめ(explain_grid_method.png) 6枚を並べたもの
背景は viewer/map.jpg(地理院タイル・淡色地図、ズーム10)。前線形成関数の線の図は c5d1ac8 までのこのファイル。
使い方: python3 explain_grid_panels.py <hourly.pkl> <stations.csv> <data> <viewer フォルダ> <出力フォルダ> <まとめの png>
"""
import sys, pickle, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; import matplotlib.patheffects as pe
plt.rcParams['font.family'] = 'IPAGothic'
from PIL import Image
import kanto_grid as K, kanto_front_line as FL
from kanto_common import load_stations
_a = sys.argv; sys.argv = ['x', '', '', '', '', 'D']; import kanto_pair5_test as PP; sys.argv = _a
from kanto_grid_cells_gsi import merc, tile_xy, LON0, LAT1

A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2])
VW, O, ALL = sys.argv[4:7]
names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
t = pd.Timestamp('2023-12-15 21:00')
T = np.array([A[n].temp.get(t, np.nan) for n in names])
ws = np.array([A[n].ws.get(t, np.nan) for n in names]); wd = np.array([A[n].wd.get(t, np.nan) for n in names])
V = -ws * np.cos(np.radians(wd)); V[ws == 0] = 0
U = -ws * np.sin(np.radians(wd)); U[ws == 0] = 0
F, Vg, Ug = (K.interp(xy, z, mask) for z in (T, V, U)); G = K.gradients(F)[0]; PK = FL.picks(sys.argv[3])
L = FL.lines(F, Vg, Ug, pick=PK[t]); Q_ = FL.prepare(F, Vg, Ug); Ts = Q_['T']; AB = np.triu_indices(len(names), 1); kp = PP.pairs(xy); PA, PB = AB[0][kp], AB[1][kp]; DP = np.minimum(np.hypot(*(xy[PA] - xy[PB]).T), 10)
hit = lambda m: np.nanmax(np.where((s_ := PP.sides(xy, PA, PB, m)) != 0, (T[PA] - T[PB]) * s_ / DP * 10, np.nan)).round(3) >= 5     # ② 5 ℃以上の組をはさむ
CA = FL.candidates(Q_); CD = [m for m in CA if hit(m)]; print('候補', len(CA), '→ 5 ℃の組をはさむ', len(CD)); CS = np.arange(np.ceil(np.nanmin(Ts) / FL.STEP_T) * FL.STEP_T, np.nanmax(Ts), FL.STEP_T); GM = np.array([max((FL.total(m) for m in CD if m['c'] == c), default=0) for c in CS])     # ℃
lonf = lambda x: x / K.KX + 140; latf = lambda y: y / K.KY + 36
slon = np.array([S[n][1] for n in names]); slat = np.array([S[n][0] for n in names])
vmin, vmax = 6, 22

img = np.asarray(Image.open(f'{VW}/map.jpg')); x0, _ = tile_xy(LON0, LAT1); _, y0 = tile_xy(LON0, LAT1); tx0, ty0 = int(x0), int(y0)
def P(lon, lat):
    mx, my = merc(lon, lat); return (mx - tx0) * 256, (my - ty0) * 256
GLON, GLAT = np.meshgrid(K.LON, K.LAT); PX, PY = P(GLON, GLAT)
ax0, ay0 = P(139.05, 37.05); ax1, ay1 = P(140.95, 34.95)
def mapax(w=7.2, h=8.6):
    fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(img, alpha=.85)
    ax.set_xlim(ax0, ax1); ax.set_ylim(ay1, ay0); ax.set_axis_off(); return fig, ax
def credit(ax): ax.text(ax1 - 8, ay1 - 8, '背景: 地理院タイル(淡色地図)', ha='right', va='bottom', fontsize=9, color='0.3')
SX, SY = P(slon, slat)

# p1 観測点
fig, ax = mapax(); cm = plt.get_cmap('RdYlBu_r')
ax.scatter(SX, SY, c=T, cmap=cm, vmin=vmin, vmax=vmax, s=120, edgecolor='k', lw=.8, zorder=3)
for x, y, v in zip(SX, SY, T):
    if np.isfinite(v): ax.text(x + 14, y - 10, f'{v:.0f}', fontsize=12, zorder=4, clip_on=True,
                               bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=.7))
credit(ax); fig.savefig(f'{O}/p1_stations.png', dpi=110); plt.close(fig)

# p2 補間した気温
fig, ax = mapax()
ax.pcolormesh(PX, PY, np.ma.masked_invalid(F), cmap=cm, vmin=vmin, vmax=vmax, shading='nearest', alpha=.8, zorder=2)
ax.contour(PX, PY, F, levels=np.arange(-10, 30, 1), colors='k', linewidths=.6, zorder=3)
ax.scatter(SX, SY, s=18, c='k', zorder=4); credit(ax)
fig.savefig(f'{O}/p2_interp.png', dpi=110); plt.close(fig)

# p3・p4 風の境目
W = dict(path_effects=[pe.Stroke(linewidth=8, foreground='w'), pe.Normal()]); BL = '#1D5FC4'
def wind_map(W_, ws, u, v, f, key):
    fig, ax = mapax(); ax.contourf(PX, PY, np.ma.masked_invalid(W_), levels=[FL.W_LV, 99], colors=['#F2B48F'], alpha=.75, zorder=2); ax.contour(PX, PY, np.ma.masked_invalid(W_), levels=[FL.W_LV], colors=BL, linewidths=5, zorder=4)
    ok = np.isfinite(ws) & (ws > 0); q = ax.quiver(SX[ok], SY[ok], u[ok], v[ok], color='#14213D', scale=62, width=.0055, zorder=6, pivot='tail'); ax.scatter(SX[np.isfinite(ws)], SY[np.isfinite(ws)], s=16, c='#14213D', zorder=6)
    ax.quiverkey(q, .84, .075, 5, '風 5 m/s', coordinates='axes', fontproperties=dict(size=17), labelpos='N'); credit(ax); fig.savefig(f'{O}/{f}', dpi=110); plt.close(fig)
wind_map(FL.smooth(Vg, FL.SIG), ws, U, V, 'p3_south.png', '南')
t4 = pd.Timestamp('2016-01-18 10:00'); g4 = lambda c: np.array([A[n][c].get(t4, np.nan) for n in names]); T4, w4, d4 = g4('temp'), g4('ws'), np.radians(g4('wd')); v4, u4 = np.where(w4 == 0, 0, -w4 * np.cos(d4)), np.where(w4 == 0, 0, -w4 * np.sin(d4)); f4 = [K.interp(xy, z, mask) for z in (T4, v4, u4)]; print('東の例', PK.get(t4)); [print('候補', m['c'], round(m['len']), round(m['G'] / 10, 2), round(FL.total(m), 1)) for m in CD]; wind_map(-FL.smooth(f4[2], FL.SIG), w4, u4, v4, 'p4_east.png', '東')

# p5 等温線ごとの温度傾度の合計
best = int(np.argmax(GM)); print('選んだ', L[0]['c'], L[0]['ty'], '一番大きい', CS[best]); assert abs(CS[best] - L[0]['c']) < 1e-6; fig, a = plt.subplots(figsize=(13, 6.6)); k = (CS >= 6) & (CS <= 22); a.bar(CS[k], GM[k], width=.38, color=['#14213D' if c == CS[best] else '#A9B4C0' for c in CS[k]])
a.text(CS[best], GM[best] * 1.03, f'{CS[best]:.1f} ℃', ha='center', va='bottom', fontsize=24, color='#14213D', fontweight='bold'); a.set_ylim(0, GM.max() * 1.18); a.set_xlabel('等温線の温度(0.5 ℃おき)', fontsize=20); a.set_ylabel('温度傾度の合計(平均 × 長さ、℃)', fontsize=20); a.tick_params(labelsize=17); a.set_xticks(range(6, 23, 2)); a.grid(axis='y', alpha=.3); a.set_axisbelow(True); [a.spines[x].set_visible(False) for x in ('top', 'right')]
fig.savefig(f'{O}/p5_gradient.png', dpi=110, bbox_inches='tight', pad_inches=.12); plt.close(fig)

# p6 選んだ等温線と風の境目
Z6 = (139.2, 140.95, 35.12, 36.3); fig, ax = plt.subplots(figsize=(9.2, 7.6)); b = L[0]['xy']; bn = L[0]['wn']
pm = ax.pcolormesh(K.LON, K.LAT, np.ma.masked_invalid(G) / 10, cmap='Greys', vmin=0, vmax=8, shading='nearest', alpha=.8); c = ax.contour(K.LON, K.LAT, Ts, levels=np.arange(0, 30, 1), colors='#A34700', linewidths=1.1)
for i in range(2, len(b) - 1, 5): ax.plot(*[f(b[i, j] + np.array([-1, 1]) * FL.SIDE_W * bn[i, j]) for j, f in ((0, lonf), (1, latf))], color='#C7600C', lw=2.6, zorder=3.5)
ax.contour(K.LON, K.LAT, np.ma.masked_invalid(FL.smooth(Vg, FL.SIG)), levels=[FL.W_LV], colors=BL, linewidths=4.5, zorder=4); ax.plot(lonf(b[:, 0]), latf(b[:, 1]), 'k', lw=6, zorder=5, **W)
lab = ax.clabel(c, levels=[8, 10, 12, 18, 20], fmt='%d℃', fontsize=15, colors='#A34700', inline=False); [z.set_path_effects([pe.Stroke(linewidth=3, foreground='w'), pe.Normal()]) for z in lab]
ax.set(xlim=Z6[:2], ylim=Z6[2:]); ax.set_aspect(1 / np.cos(np.radians(36))); ax.set_axis_off(); cax = fig.add_axes([.60, .13, .3, .02]); cb = plt.colorbar(pm, cax=cax, orientation='horizontal', ticks=[0, 4, 8]); cb.set_label('温度傾度(℃/10 km)', fontsize=15); cb.ax.tick_params(labelsize=13); cb.ax.xaxis.set_label_position('top')
fig.savefig(f'{O}/p6_line.png', dpi=130, bbox_inches='tight', pad_inches=.05); plt.close(fig)

# まとめ
fig = plt.figure(figsize=(16, 10.6)); gs = fig.add_gridspec(2, 40, height_ratios=[1, .82], hspace=.1, wspace=.3, left=.01, right=.99, top=.9, bottom=.01)
for g, n, s in [(gs[0, 0:10], 'p1_stations', '① 60地点の気温(℃)'), (gs[0, 10:20], 'p2_interp', '② 約5 kmの格子に補間'), (gs[0, 20:30], 'p3_south', '③ 風の境目(青 = 南風成分 1 m/s)'), (gs[0, 30:40], 'p4_east', '③\' 東風成分の例(2016年1月18日10時)'),
                (gs[1, 0:20], 'p5_gradient', '④ 風の境目と並ぶ等温線のうち、温度傾度の合計が一番大きいものを選ぶ'), (gs[1, 20:38], 'p6_line', '⑤ 選んだ等温線(黒)と風の境目(青)、±20 km(橙)')]:
    ax = fig.add_subplot(g); ax.imshow(np.asarray(Image.open(f'{O}/{n}.png'))); ax.set_anchor('NW'); ax.set_axis_off(); ax.set_title(s, fontsize=13, loc='left')
fig.suptitle('不連続線(前線ライン)の引き方(2023年12月15日21時)', fontsize=19, x=.01, ha='left', y=.975); fig.savefig(ALL, dpi=100, bbox_inches='tight', pad_inches=.15)
print('線', [(r['ty'], r['c'], round(r['len']), round(r['G'], 1)) for r in L], '合計', {float(c): round(float(v), 2) for c, v in zip(CS, GM) if v})
