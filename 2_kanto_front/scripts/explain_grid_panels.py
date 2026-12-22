"""格子法の説明スライド用の図を、手順ごとに1枚ずつ作る(2023-12-15 21時JST、日本語ラベル)。
  p1_stations.png  観測点の気温(60地点)
  p2_interp.png    0.05°格子に補間した気温と等温線
  p3_gradient.png  温度傾度と、しきい値(上位20% = 13.0 ℃/100 km)以上の所、前線ライン
  p4_zoom.png      拡大: 格子点と、線を引く位置
  p5_section.png   南北の断面: 気温と温度傾度、線を引く位置
背景は viewer/map.jpg(地理院タイル・淡色地図、ズーム10)。
使い方: python3 explain_grid_panels.py <hourly.pkl> <stations.csv> <data> <viewer フォルダ> <出力フォルダ>
"""
import sys, pickle, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'IPAGothic'
from PIL import Image
import kanto_grid as K
from kanto_profile_runs import threshold
from kanto_profile_events import is_boso
from kanto_common import load_stations
from kanto_grid_cells_gsi import merc, tile_xy, LON0, LAT1

A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2])
THR = threshold(sys.argv[3])                    # 上位20%(採用した条件)
VW, O = sys.argv[4], sys.argv[5]
names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
t = pd.Timestamp('2023-12-15 21:00')
T = np.array([A[n].temp.get(t, np.nan) for n in names])
ws = np.array([A[n].ws.get(t, np.nan) for n in names]); wd = np.array([A[n].wd.get(t, np.nan) for n in names])
V = -ws * np.cos(np.radians(wd)); V[ws == 0] = 0
F = K.interp(xy, T, mask); G, TFP, nx, ny = K.gradients(F); Vg = K.interp(xy, V, mask); U = -ws * np.sin(np.radians(wd)); U[ws == 0] = 0; Ug = K.interp(xy, U, mask)
runs = [r for r in K.front_runs(G, TFP, nx, ny, Vg, THR, 50, U=Ug) if K.wind_ok(r) and not is_boso(r['xy'])]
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
    if np.isfinite(v): ax.text(x + 14, y - 10, f'{v:.0f}', fontsize=12, weight='bold', zorder=4,
                               bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=.7))
credit(ax); fig.savefig(f'{O}/p1_stations.png', dpi=110); plt.close(fig)

# p2 補間した気温
fig, ax = mapax()
ax.pcolormesh(PX, PY, np.ma.masked_invalid(F), cmap=cm, vmin=vmin, vmax=vmax, shading='nearest', alpha=.8, zorder=2)
ax.contour(PX, PY, F, levels=np.arange(-10, 30, 1), colors='k', linewidths=.6, zorder=3)
ax.scatter(SX, SY, s=18, c='k', zorder=4); credit(ax)
fig.savefig(f'{O}/p2_interp.png', dpi=110); plt.close(fig)

# p3 温度傾度
fig, ax = mapax()
Gm = np.ma.masked_invalid(G)
pm = ax.pcolormesh(PX, PY, Gm, cmap='Greys', vmin=0, vmax=50, shading='nearest', alpha=.85, zorder=2)
ax.contourf(PX, PY, np.where(np.isfinite(G), G, 0), levels=[THR, 999], colors='none', hatches=['///'], zorder=3)
ax.contour(PX, PY, np.where(np.isfinite(G), G, 0), levels=[THR], colors='#B9471A', linewidths=2, zorder=3)
for r in runs:
    lx, ly = P(lonf(r['xy'][:, 0]), latf(r['xy'][:, 1])); ax.plot(lx, ly, color='w', lw=7, zorder=4); ax.plot(lx, ly, 'k', lw=4, zorder=5)
r0 = max(runs, key=lambda r: r['len_km']); mid = r0['xy'][len(r0['xy']) // 2]
zx, zy = round(lonf(mid[0]) / .05) * .05, round(latf(mid[1]) / .05) * .05
Z = (zx - .3, zx + .3, zy - .25, zy + .25)
bx0, by0 = P(Z[0], Z[3]); bx1, by1 = P(Z[1], Z[2])
ax.plot([bx0, bx1, bx1, bx0, bx0], [by0, by0, by1, by1, by0], color='#2F5D8A', lw=3, zorder=6)
cax = fig.add_axes([0.06, 0.05, 0.35, 0.02]); cb = plt.colorbar(pm, cax=cax, orientation='horizontal'); cb.set_label('温度傾度(℃/100 km)', fontsize=11)
credit(ax); fig.savefig(f'{O}/p3_gradient.png', dpi=110); plt.close(fig)

# p4 拡大
fig, ax = plt.subplots(figsize=(7.2, 6.6))
ix = (K.LON >= Z[0] - 1e-6) & (K.LON <= Z[1] + 1e-6); iy = (K.LAT >= Z[2] - 1e-6) & (K.LAT <= Z[3] + 1e-6)
LX, LY = np.meshgrid(K.LON[ix], K.LAT[iy]); tf = TFP[np.ix_(iy, ix)]; gg = G[np.ix_(iy, ix)]; ff = F[np.ix_(iy, ix)]
ax.contour(LX, LY, ff, levels=np.arange(-10, 30, 1), colors='0.65', linewidths=.8)
big = gg >= THR
for m, c, s, e in [((tf > 0) & ~big, '#D9534F', 30, 'none'), ((tf <= 0) & ~big, '#4A7BB7', 30, 'none'),
                   ((tf > 0) & big, '#D9534F', 70, 'k'), ((tf <= 0) & big, '#4A7BB7', 70, 'k')]:
    ax.scatter(LX[m], LY[m], s=s, c=c, edgecolor=e, lw=1.2, alpha=1 if e == 'k' else .5, zorder=3)
for r in runs: ax.plot(lonf(r['xy'][:, 0]), latf(r['xy'][:, 1]), 'k', lw=4, zorder=4)
ax.set(xlim=(Z[0] - .02, Z[1] + .02), ylim=(Z[2] - .02, Z[3] + .02)); ax.set_aspect(1 / np.cos(np.radians(36)))
ax.set_xlabel('経度(°E)', fontsize=12); ax.set_ylabel('緯度(°N)', fontsize=12); ax.tick_params(labelsize=10)
fig.tight_layout(); fig.savefig(f'{O}/p4_zoom.png', dpi=110); plt.close(fig)

# p5 断面
j = int(np.argmin(abs(K.LON - zx))); ok = np.isfinite(F[:, j]); la = K.LAT[ok]
fig, ax1 = plt.subplots(figsize=(13, 5.2))
ax1.plot(la, F[ok, j], '-o', color='#C0392B', ms=4, lw=2.5); ax1.set_ylabel('気温(℃)', color='#C0392B', fontsize=13)
ax2 = ax1.twinx(); ax2.plot(la, G[ok, j], '-o', color='#222222', ms=4, lw=2); ax2.set_ylabel('温度傾度(℃/100 km)', fontsize=13)
ax2.axhline(THR, color='#B9471A', ls=':', lw=1.6)
tf = TFP[ok, j]
for k in range(len(la) - 1):
    if np.isfinite(tf[k] * tf[k + 1]) and np.sign(tf[k]) != np.sign(tf[k + 1]) and max(G[ok, j][k], G[ok, j][k + 1]) >= THR:
        y0_ = la[k] + (la[k + 1] - la[k]) * tf[k] / (tf[k] - tf[k + 1])
        if min(np.hypot(lonf(q[:, 0]) - K.LON[j], latf(q[:, 1]) - y0_).min() for q in (r['xy'] for r in runs)) < .05: ax1.axvline(y0_, color='k', lw=4, alpha=.55)     # 条件を満たした線だけ
        print('cross', la[k], la[k + 1], tf[k], tf[k + 1], y0_)
ax1.set_xlabel(f'緯度(東経{K.LON[j]:.2f}°に沿って、左が南・右が北)', fontsize=12); ax1.grid(alpha=.3)
ax1.tick_params(labelsize=11); ax2.tick_params(labelsize=11)
fig.tight_layout(); fig.savefig(f'{O}/p5_section.png', dpi=110); plt.close(fig)
print('THR', THR, 'runs', [(round(r['len_km']), round(r['G_mean'], 1), round(r['dv'], 1)) for r in runs], 'Z', Z, 'col', K.LON[j])
print('Gmax col', np.nanmax(G[ok, j]).round(1), 'T south/north', F[ok, j][:3].round(1), F[ok, j][-3:].round(1))
