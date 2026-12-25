"""前線の見つけ方(格子法)の説明図。手順ごとの図と、それをまとめた1枚を作る(2023-12-15 21時JST = No.273 の途中、日本語ラベル)。線の引き方は検出と同じ kanto_front_line.py。
  p1_stations.png      観測点の気温(60地点)
  p2_interp.png        0.05°格子に補間した気温と等温線
  p3_gradient.png      温度傾度と、しきい値(上位20% = 13.0 ℃/100 km)以上の所
  p4_frontogenesis.png 前線形成関数と、観測点の風、前線ライン、拡大する範囲
  p5_zoom.png          拡大: 前線形成関数の帯の真ん中を通る等温線(T = T*)と前線ライン
  p6_section.png       南北の断面: 気温と T*、前線形成関数、線を引く位置
  まとめ(explain_grid_method.png) 6枚を並べたもの
背景は viewer/map.jpg(地理院タイル・淡色地図、ズーム10)。以前の引き方(温度傾度の山の頂上)の図は b96880c:archive/4_condition_tests/scripts/explain_grid_method_tfp.py。
使い方: python3 explain_grid_panels.py <hourly.pkl> <stations.csv> <data> <viewer フォルダ> <出力フォルダ> <まとめの png>
"""
import sys, pickle, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; import matplotlib.patheffects as pe
plt.rcParams['font.family'] = 'IPAGothic'
from PIL import Image
import kanto_grid as K, kanto_front_line as FL
from kanto_profile_runs import threshold
from kanto_common import load_stations
from kanto_grid_cells_gsi import merc, tile_xy, LON0, LAT1

A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2])
THR = threshold(sys.argv[3])                    # 上位20%(採用した条件)
VW, O, ALL = sys.argv[4:7]
names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
t = pd.Timestamp('2023-12-15 21:00')
T = np.array([A[n].temp.get(t, np.nan) for n in names])
ws = np.array([A[n].ws.get(t, np.nan) for n in names]); wd = np.array([A[n].wd.get(t, np.nan) for n in names])
V = -ws * np.cos(np.radians(wd)); V[ws == 0] = 0
U = -ws * np.sin(np.radians(wd)); U[ws == 0] = 0
F, Vg, Ug = (K.interp(xy, z, mask) for z in (T, V, U)); G = K.gradients(F)[0]
L = FL.lines(F, Vg, Ug, THR); Ts, Vs, Us = (FL.smooth(z, FL.SIG) for z in (F, Vg, Ug)); H = FL.frontogenesis(Ts, Vs, Us); D = FL.band_center(Ts, H)     # D = T - T*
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

# p3 温度傾度
fig, ax = mapax(); Gz = np.where(np.isfinite(G), G, 0); Hz = np.where(np.isfinite(H), H, 0)
def bar(fig, pm, label, ticks):
    cax = fig.add_axes([0.06, 0.06, 0.38, 0.02]); cb = plt.colorbar(pm, cax=cax, orientation='horizontal', ticks=ticks); cb.set_label(label, fontsize=15); cb.ax.tick_params(labelsize=13)
    cb.ax.xaxis.set_label_position('top')
pm = ax.pcolormesh(PX, PY, np.ma.masked_invalid(G), cmap='Greys', vmin=0, vmax=50, shading='nearest', alpha=.85, zorder=2)
ax.contourf(PX, PY, Gz, levels=[THR, 999], colors='none', hatches=['///'], zorder=3); ax.contour(PX, PY, Gz, levels=[THR], colors='#B9471A', linewidths=2, zorder=3)
bar(fig, pm, '温度傾度(℃/100 km)', [0, 13, 25, 50]); credit(ax); fig.savefig(f'{O}/p3_gradient.png', dpi=110); plt.close(fig)

# p4 前線形成関数
Z = (139.65, 140.25, 35.5, 36.0); W = dict(path_effects=[pe.Stroke(linewidth=8, foreground='w'), pe.Normal()])
band = np.ma.masked_less(np.ma.masked_invalid(H), FL.FMIN)
fig, ax = mapax(); pm = ax.pcolormesh(PX, PY, band, cmap='Purples', vmin=-4, vmax=30, shading='nearest', alpha=.85, zorder=2); pm.set_clim(-4, 30)
ax.contour(PX, PY, Ts, levels=np.arange(-10, 30, 1), colors='0.35', linewidths=.7, zorder=3)
for r in L: ax.plot(*P(lonf(r['xy'][:, 0]), latf(r['xy'][:, 1])), 'k', lw=4.5, zorder=5, **W)
ok = np.isfinite(ws) & (ws > 0); q = ax.quiver(SX[ok], SY[ok], U[ok], V[ok], color='#1F4E79', scale=62, width=.0055, zorder=6, pivot='tail')
ax.quiverkey(q, .84, .075, 5, '風 5 m/s', coordinates='axes', fontproperties=dict(size=15), labelpos='N')
bx0, by0 = P(Z[0], Z[3]); bx1, by1 = P(Z[1], Z[2]); ax.plot([bx0, bx1, bx1, bx0, bx0], [by0, by0, by1, by1, by0], color='#2F5D8A', lw=3, zorder=7)
bar(fig, pm, '前線形成関数(℃/100 km/時)', [1, 10, 20, 30]); fig.axes[-1].set_xlim(1, 30)
credit(ax); fig.savefig(f'{O}/p4_frontogenesis.png', dpi=110); plt.close(fig)

# p5 拡大
fig, ax = plt.subplots(figsize=(7.2, 6.6))
ax.pcolormesh(K.LON, K.LAT, band, cmap='Purples', vmin=-4, vmax=30, shading='nearest')
c = ax.contour(K.LON, K.LAT, Ts, levels=np.arange(0, 30, 1), colors='0.35', linewidths=1)
for r in L: ax.plot(lonf(r['xy'][:, 0]), latf(r['xy'][:, 1]), 'k', lw=5, zorder=4, **W)
lab = ax.clabel(c, levels=[10, 12, 16, 18], fmt='%d℃', fontsize=14, colors='k', inline=False)
for z in lab: z.set_path_effects([pe.Stroke(linewidth=3, foreground='w'), pe.Normal()])
ax.set(xlim=Z[:2], ylim=Z[2:]); ax.set_aspect(1 / np.cos(np.radians(36)))
ax.set_xlabel('経度(°E)', fontsize=15); ax.set_ylabel('緯度(°N)', fontsize=15); ax.tick_params(labelsize=13)
fig.tight_layout(); fig.savefig(f'{O}/p5_zoom.png', dpi=110); plt.close(fig)

# p6 断面(上下2段。上 = 気温と T*、下 = 前線形成関数)
j = int(np.argmin(abs(K.LON - 139.95))); la, tc, st, h = K.LAT, Ts[:, j], (Ts - D)[:, j], H[:, j]; d = D[:, j]
y0 = [la[k] + .05 * d[k] / (d[k] - d[k + 1]) for k in range(len(la) - 1) if d[k] * d[k + 1] < 0 and h[k] >= FL.FMIN]; assert len(y0) == 1; y0 = y0[0]
near = min(np.hypot(lonf(r['xy'][:, 0]) - K.LON[j], latf(r['xy'][:, 1]) - y0).min() for r in L); assert near < .02, near
fig, (a1, a2) = plt.subplots(2, 1, figsize=(13, 6.6), sharex=True, gridspec_kw=dict(height_ratios=[1.25, 1], hspace=.1))
a1.plot(la, tc, color='#C0392B', lw=3.5); a1.plot(la, st, '--', color='0.3', lw=2.2); t0 = np.interp(y0, la, tc); a1.plot(y0, t0, 'o', ms=13, c='k', zorder=5)
a1.set_ylabel('気温(℃)', fontsize=17); a1.set_ylim(6, 23); a1.text(35.2, 21.3, '気温(暖かい空気)', color='#C0392B', fontsize=17); a1.text(36.2, 10.4, '気温(冷たい空気)', color='#C0392B', fontsize=17)
a1.text(36.2, st[np.argmin(abs(la - 36.3))] + .7, f'帯の中の平均気温(約{t0:.0f} ℃)', color='0.2', fontsize=17)
x = np.linspace(la[0], la[-1], 2000); hx = np.interp(x, la, h); a2.fill_between(x, 0, hx, where=hx >= FL.FMIN, color='#B7A5D6'); a2.plot(la, h, color='#6A51A3', lw=3); a2.axhline(FL.FMIN, color='#B9471A', ls=':', lw=2.2)
a2.text(36.2, FL.FMIN + 1.2, 'しきい値 1 ℃/100 km/時', color='#B9471A', fontsize=17); a2.set_ylabel('前線形成関数\n(℃/100 km/時)', fontsize=17); a2.set_ylim(-4, 23)
for a in (a1, a2): a.axvline(y0, color='k', lw=3, alpha=.6); a.grid(alpha=.3); a.tick_params(labelsize=15)
a2.text(y0 + .02, 20.3, '前線ライン', fontsize=17); a2.set_xlim(35.05, 36.8); a2.set_xlabel(f'緯度(°N)。東経{K.LON[j]:.2f}°に沿った断面(左が南、右が北)', fontsize=16)
fig.savefig(f'{O}/p6_section.png', dpi=110, bbox_inches='tight', pad_inches=.12); plt.close(fig)

# まとめ
fig = plt.figure(figsize=(16, 11.6)); gs = fig.add_gridspec(2, 40, height_ratios=[1, 1.02], hspace=.1, wspace=.3, left=.01, right=.99, top=.9, bottom=.01)
for g, n, s in [(gs[0, 0:10], 'p1_stations', '① 60地点の気温(℃)'), (gs[0, 10:20], 'p2_interp', '② 約5 kmの格子に補間'), (gs[0, 20:30], 'p3_gradient', f'③ 温度傾度(斜線 = {THR:.1f} ℃/100 km 以上)'), (gs[0, 30:40], 'p4_frontogenesis', '④ 前線形成関数(紫)と風、前線(黒)'),
                (gs[1, 14:40], 'p6_section', '⑥ 南北の断面: 気温が「帯の中の平均気温」になる所に線を引く'), (gs[1, 0:14], 'p5_zoom', '⑤ ④の青枠を拡大(灰色 = 等温線)')]:
    ax = fig.add_subplot(g); ax.imshow(np.asarray(Image.open(f'{O}/{n}.png'))); ax.set_anchor('NW'); ax.set_axis_off(); ax.set_title(s, fontsize=13, loc='left')
fig.suptitle('前線ラインの引き方(2023年12月15日21時、暫定の条件)', fontsize=19, x=.01, ha='left', y=.975); fig.savefig(ALL, dpi=100, bbox_inches='tight', pad_inches=.15)
print('THR', THR, 'lines', [(r['ty'], round(r['len']), round(r['G'], 1), round(r['ff'], 1)) for r in L], 'section', round(y0, 3), 'T*', round(t0, 2), 'near', round(near, 4), 'ff peak lat', la[np.nanargmax(h)], np.nanmax(h).round(1))
