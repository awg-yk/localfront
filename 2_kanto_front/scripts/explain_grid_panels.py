"""前線の見つけ方(格子法)の説明図。手順ごとの図と、それをまとめた1枚を作る(2023-12-15 21時JST = No.300 の途中、日本語ラベル)。線の引き方は検出と同じ kanto_front_line.py。
  p1_stations.png      観測点の気温(60地点)
  p2_interp.png        0.05°格子に補間した気温と等温線
  p3_gradient.png      温度傾度(前線形成関数のもとになる量。しきい値は使わない)
  p4_frontogenesis.png 前線形成関数と、観測点の風、前線ライン、拡大する範囲
  p5_zoom.png          拡大: 選んだ等温線と前線形成関数
  p6_sum.png           等温線ごとの、線に沿った前線形成関数の合計(平均 × 長さ)。一番大きい等温線を選ぶ
  p7_shift.png         選んだ等温線(点線)を、±10 km の中(橙の線)で前線形成関数の重心へ寄せた前線ライン(黒)。寄せた分がよく分かる 2015-12-10 21時(No.107)の例。2009-11-04 23時(No.1)は、F ≥ 1 にしてから房総で曲がる線になったので使わない
  まとめ(explain_grid_method.png) 7枚を並べたもの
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
THR = threshold(sys.argv[3])                    # 0 = 温度傾度のしきい値は使わない
VW, O, ALL = sys.argv[4:7]
names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
t = pd.Timestamp('2023-12-15 21:00')
T = np.array([A[n].temp.get(t, np.nan) for n in names])
ws = np.array([A[n].ws.get(t, np.nan) for n in names]); wd = np.array([A[n].wd.get(t, np.nan) for n in names])
V = -ws * np.cos(np.radians(wd)); V[ws == 0] = 0
U = -ws * np.sin(np.radians(wd)); U[ws == 0] = 0
F, Vg, Ug = (K.interp(xy, z, mask) for z in (T, V, U)); G = K.gradients(F)[0]
L = FL.lines(F, Vg, Ug, THR, pick=FL.picks(sys.argv[3])[t]); Ts, Vs, Us = (FL.smooth(z, FL.SIG) for z in (F, Vg, Ug)); H = FL.frontogenesis(Ts, Vs, Us); Q_ = FL.prepare(F, Vg, Ug); CS = np.arange(np.ceil(np.nanmin(Ts) / FL.STEP_T) * FL.STEP_T, np.nanmax(Ts), FL.STEP_T); SUM = [max((m['ff'] * m['len'] / 100 for m in FL.trace(Q_, Ts - c, THR, FL.L_MIN, '南東', True, float(c))), default=0) for c in CS]     # 等温線ごとの合計(℃/時)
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
bar(fig, pm, '温度傾度(℃/100 km)', [0, 25, 50]); credit(ax); fig.savefig(f'{O}/p3_gradient.png', dpi=110); plt.close(fig)

# p4 前線形成関数
Z = (139.65, 140.25, 35.5, 36.0); W = dict(path_effects=[pe.Stroke(linewidth=8, foreground='w'), pe.Normal()])
band = np.ma.masked_less(np.ma.masked_invalid(H), FL.FMIN)
fig, ax = mapax(); pm = ax.pcolormesh(PX, PY, band, cmap='Purples', vmin=-4, vmax=30, shading='nearest', alpha=.85, zorder=2); pm.set_clim(-4, 30)
ax.contour(PX, PY, Ts, levels=np.arange(-10, 30, 1), colors='0.35', linewidths=.7, zorder=3)
for r in L: ax.plot(*P(lonf(r['xy'][:, 0]), latf(r['xy'][:, 1])), 'k', lw=4.5, zorder=5, **W)
ok = np.isfinite(ws) & (ws > 0); q = ax.quiver(SX[ok], SY[ok], U[ok], V[ok], color='#1F4E79', scale=62, width=.0055, zorder=6, pivot='tail')
ax.quiverkey(q, .84, .075, 5, '風 5 m/s', coordinates='axes', fontproperties=dict(size=15), labelpos='N')
bx0, by0 = P(Z[0], Z[3]); bx1, by1 = P(Z[1], Z[2]); ax.plot([bx0, bx1, bx1, bx0, bx0], [by0, by0, by1, by1, by0], color='#2F5D8A', lw=3, zorder=7)
bar(fig, pm, '前線形成関数(℃/100 km/時)', [0, 10, 20, 30]); fig.axes[-1].set_xlim(0, 30)
credit(ax); fig.savefig(f'{O}/p4_frontogenesis.png', dpi=110); plt.close(fig)

# p5 拡大
fig, ax = plt.subplots(figsize=(7.2, 6.6))
ax.pcolormesh(K.LON, K.LAT, band, cmap='Purples', vmin=-4, vmax=30, shading='nearest')
c = ax.contour(K.LON, K.LAT, Ts, levels=np.arange(0, 30, 1), colors='0.35', linewidths=1)
for r in L: b = r['base']['xy']; ax.plot(lonf(b[:, 0]), latf(b[:, 1]), 'k', lw=5, zorder=4, **W)     # 選んだ等温線(位置を直す前)
lab = ax.clabel(c, levels=[10, 12, 16, 18], fmt='%d℃', fontsize=14, colors='k', inline=False)
for z in lab: z.set_path_effects([pe.Stroke(linewidth=3, foreground='w'), pe.Normal()])
ax.set(xlim=Z[:2], ylim=Z[2:]); ax.set_aspect(1 / np.cos(np.radians(36)))
ax.set_xlabel('経度(°E)', fontsize=15); ax.set_ylabel('緯度(°N)', fontsize=15); ax.tick_params(labelsize=13)
fig.tight_layout(); fig.savefig(f'{O}/p5_zoom.png', dpi=110); plt.close(fig)

# p6 等温線ごとの合計
best = int(np.argmax(SUM)); assert abs(CS[best] - L[0]['c']) < 1e-6; fig, a = plt.subplots(figsize=(13, 6.6)); k = (CS >= 6) & (CS <= 22); a.bar(CS[k], np.array(SUM)[k], width=.38, color=['#14213D' if c == CS[best] else '#B7A5D6' for c in CS[k]])
a.text(CS[best], SUM[best] * 1.03, f'{CS[best]:.1f} ℃', ha='center', va='bottom', fontsize=24, color='#14213D', fontweight='bold'); a.set_ylim(0, max(SUM) * 1.18); a.set_xlabel('等温線の温度(0.5 ℃おき)', fontsize=20); a.set_ylabel('前線形成関数の合計(℃/時)', fontsize=20); a.tick_params(labelsize=17); a.set_xticks(range(6, 23, 2)); a.grid(axis='y', alpha=.3); a.set_axisbelow(True); [a.spines[x].set_visible(False) for x in ('top', 'right')]
fig.savefig(f'{O}/p6_sum.png', dpi=110, bbox_inches='tight', pad_inches=.12); plt.close(fig)

# p7 等温線を重心へ寄せる(別の時刻)
t7, W7 = pd.Timestamp('2015-12-10 21:00'), (139.42, 140.96, 35.04, 36.04); g7 = lambda q: np.array([A[n][q].get(t7, np.nan) for n in names]); w7, d7 = g7('ws'), np.radians(g7('wd')); v7, u7 = np.where(w7 == 0, 0, -w7 * np.cos(d7)), np.where(w7 == 0, 0, -w7 * np.sin(d7)); q7 = [K.interp(xy, z, mask) for z in (g7('temp'), v7, u7)]; p7 = FL.prepare(*q7); m7 = FL.lines(*q7, 0, pick=FL.picks(sys.argv[3])[t7])[0]
b = m7['base']['xy']; bn = FL.normal(b, b, m7['base']['wn']); fig, ax = plt.subplots(figsize=(9.2, 7.4)); H7 = p7['H']; ax.pcolormesh(K.LON, K.LAT, np.ma.masked_less(np.ma.masked_invalid(H7), FL.FMIN), cmap='Purples', vmin=-3, vmax=14, shading='nearest')
c = ax.contour(K.LON, K.LAT, p7['T'], levels=np.arange(0, 30, 1), colors='0.45', linewidths=1); lab = ax.clabel(c, levels=[10, 12, 16], fmt='%d℃', fontsize=14, colors='k', inline=False); [z.set_path_effects([pe.Stroke(linewidth=3, foreground='w'), pe.Normal()]) for z in lab]
for i in range(2, len(b) - 1, 5): ax.plot(*[f(b[i, k] + np.array([-1, 1]) * FL.RANGE * bn[i, k]) for k, f in ((0, lonf), (1, latf))], color='#C7600C', lw=2.4, zorder=3.5)
ax.plot(lonf(b[:, 0]), latf(b[:, 1]), color='#14213D', lw=3, ls=(0, (1.6, 1.4)), zorder=5); ax.plot(lonf(m7['xy'][:, 0]), latf(m7['xy'][:, 1]), 'k', lw=5.5, zorder=4, **W); ok = np.isfinite(w7) & (w7 > 0); q = ax.quiver(slon[ok], slat[ok], u7[ok], v7[ok], color='#1F4E79', scale=60, width=.005, zorder=6, pivot='tail', clip_on=True); ax.quiverkey(q, .9, .06, 5, '風 5 m/s', coordinates='axes', fontproperties=dict(size=14), labelpos='N')
ax.set(xlim=W7[:2], ylim=W7[2:]); ax.set_aspect(1 / np.cos(np.radians(36))); ax.set_axis_off(); fig.tight_layout(pad=.2); fig.savefig(f'{O}/p7_shift.png', dpi=130); plt.close(fig)

# まとめ
fig = plt.figure(figsize=(16, 10.6)); gs = fig.add_gridspec(2, 40, height_ratios=[1, .82], hspace=.1, wspace=.3, left=.01, right=.99, top=.9, bottom=.01)
for g, n, s in [(gs[0, 0:10], 'p1_stations', '① 60地点の気温(℃)'), (gs[0, 10:20], 'p2_interp', '② 約5 kmの格子に補間'), (gs[0, 20:30], 'p3_gradient', '③ 温度傾度'), (gs[0, 30:40], 'p4_frontogenesis', '④ 前線形成関数(紫)と風、前線(黒)'),
                (gs[1, 0:15], 'p6_sum', '⑤ 前線形成関数の合計が一番大きい等温線を選ぶ'), (gs[1, 15:26], 'p5_zoom', '⑥ 選んだ等温線(④の青枠)'), (gs[1, 26:40], 'p7_shift', '⑦ ±10 kmの中で重心へ寄せる(別の例: 2015年12月10日21時)')]:
    ax = fig.add_subplot(g); ax.imshow(np.asarray(Image.open(f'{O}/{n}.png'))); ax.set_anchor('NW'); ax.set_axis_off(); ax.set_title(s, fontsize=13, loc='left')
fig.suptitle('不連続線(前線ライン)の引き方(2023年12月15日21時)', fontsize=19, x=.01, ha='left', y=.975); fig.savefig(ALL, dpi=100, bbox_inches='tight', pad_inches=.15)
print('線', [(r['ty'], r['c'], round(r['len']), round(r['G'], 1), round(r['ff'], 1)) for r in L], '合計', {float(c): round(float(v), 1) for c, v in zip(CS, SUM) if v})
