"""格子法の計算の流れを1枚で説明する図(2023-12-15 21時JST)。
(a) 観測点の気温 → (b) 0.05°格子に補間した気温 → (c) 温度傾度 G としきい値 → (d) 拡大: 格子点と前線ラインの位置
(e) 南北の断面(東経140.0°): 気温、G、TFP。前線ラインは G が最大になる所(TFP = 0)に引かれる。
使い方: python3 explain_grid_method.py <hourly.pkl> <stations.csv> <data> <出力png>
"""
import sys, pickle, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import kanto_grid as K
from kanto_profile_runs import threshold
from kanto_profile_events import is_boso
from kanto_common import load_stations

A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2])
THR = threshold(sys.argv[3])                    # 上位20%(採用した条件)
names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
t = pd.Timestamp('2023-12-15 21:00')
T = np.array([A[n].temp.get(t, np.nan) for n in names])
ws = np.array([A[n].ws.get(t, np.nan) for n in names]); wd = np.array([A[n].wd.get(t, np.nan) for n in names])
V = -ws * np.cos(np.radians(wd)); V[ws == 0] = 0
F = K.interp(xy, T, mask); G, TFP, nx, ny = K.gradients(F); Vg = K.interp(xy, V, mask); U = -ws * np.sin(np.radians(wd)); U[ws == 0] = 0; Ug = K.interp(xy, U, mask)
runs = [r for r in K.front_runs(G, TFP, nx, ny, Vg, THR, 50, U=Ug) if K.wind_ok(r) and not is_boso(r['xy'])]
lon = lambda x: x / K.KX + 140; lat = lambda y: y / K.KY + 36
slon = np.array([S[n][1] for n in names]); slat = np.array([S[n][0] for n in names])
vmin, vmax = np.nanpercentile(T, 2), np.nanpercentile(T, 98)

# TFP = 0 の線(全部)を経度・緯度で
fig0 = plt.figure(); cs = fig0.add_subplot(111).contour(K.LON, K.LAT, TFP, levels=[0]); zero = cs.allsegs[0]; plt.close(fig0)

fig = plt.figure(figsize=(16, 10.5))
gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.78], hspace=0.28, wspace=0.32)
ext = dict(xlim=(139.0, 141.0), ylim=(34.85, 37.2))
def base(ax, title):
    ax.set(**ext); ax.set_aspect(1 / np.cos(np.radians(36))); ax.set_title(title, fontsize=10.5, loc='left')
    ax.set_xticks([139, 139.5, 140, 140.5, 141]); ax.tick_params(labelsize=8)

ax = fig.add_subplot(gs[0, 0]); base(ax, '(a) Observations: 60 AMeDAS stations\n    (temperature, C)')
sc = ax.scatter(slon, slat, c=T, cmap='RdYlBu_r', vmin=vmin, vmax=vmax, s=46, edgecolor='k', lw=.4)
for x, y, v in zip(slon, slat, T):
    if np.isfinite(v): ax.text(x + .03, y + .02, f'{v:.0f}', fontsize=6.5)

ax = fig.add_subplot(gs[0, 1]); base(ax, '(b) Interpolated to a 0.05 deg grid\n    (about 4.5 km x 5.6 km, thin-plate spline)')
ax.pcolormesh(K.LON, K.LAT, F, cmap='RdYlBu_r', vmin=vmin, vmax=vmax, shading='nearest')
ax.contour(K.LON, K.LAT, F, levels=np.arange(-10, 30, 1), colors='k', linewidths=.4)
ax.scatter(slon, slat, s=8, c='k')

ax = fig.add_subplot(gs[0, 2]); base(ax, f'(c) Temperature gradient G (C/100 km)\n    hatched: G >= {THR:.1f} (top 20%)')
pm = ax.pcolormesh(K.LON, K.LAT, G, cmap='Greys', vmin=0, vmax=50, shading='nearest')
ax.contourf(K.LON, K.LAT, np.where(np.isfinite(G), G, 0), levels=[THR, 999], colors='none', hatches=['////'])
ax.contour(K.LON, K.LAT, np.where(np.isfinite(G), G, 0), levels=[THR], colors='C3', linewidths=1)
for r in runs: ax.plot(lon(r['xy'][:, 0]), lat(r['xy'][:, 1]), 'k', lw=3)
plt.colorbar(pm, ax=ax, shrink=.6, pad=.02).ax.tick_params(labelsize=8)
# 拡大する範囲
r0 = max(runs, key=lambda r: r['len_km']); mid = r0['xy'][len(r0['xy']) // 2]
zx, zy = round(lon(mid[0]) / .05) * .05, round(lat(mid[1]) / .05) * .05
Z = (zx - .3, zx + .3, zy - .25, zy + .25)
ax.add_patch(Rectangle((Z[0], Z[2]), Z[1] - Z[0], Z[3] - Z[2], fill=False, ec='C0', lw=2))

ax = fig.add_subplot(gs[0, 3]); ax.set_title('(d) Zoom of the blue box in (c)\n    dots = grid points', fontsize=10.5, loc='left')
ix = (K.LON >= Z[0] - 1e-6) & (K.LON <= Z[1] + 1e-6); iy = (K.LAT >= Z[2] - 1e-6) & (K.LAT <= Z[3] + 1e-6)
LX, LY = np.meshgrid(K.LON[ix], K.LAT[iy]); tf = TFP[np.ix_(iy, ix)]; gg = G[np.ix_(iy, ix)]; ff = F[np.ix_(iy, ix)]
ax.contour(LX, LY, ff, levels=np.arange(-10, 30, 1), colors='0.6', linewidths=.6)
big = gg >= THR
ax.scatter(LX[(tf > 0) & ~big], LY[(tf > 0) & ~big], s=22, c='C3', alpha=.45)
ax.scatter(LX[(tf <= 0) & ~big], LY[(tf <= 0) & ~big], s=22, c='C0', alpha=.45)
ax.scatter(LX[(tf > 0) & big], LY[(tf > 0) & big], s=46, c='C3', edgecolor='k', lw=1)
ax.scatter(LX[(tf <= 0) & big], LY[(tf <= 0) & big], s=46, c='C0', edgecolor='k', lw=1)
for s in zero: ax.plot(s[:, 0], s[:, 1], color='k', lw=1, ls='--')
for r in runs: ax.plot(lon(r['xy'][:, 0]), lat(r['xy'][:, 1]), 'k', lw=3.5)
ax.set(xlim=(Z[0] - .02, Z[1] + .02), ylim=(Z[2] - .02, Z[3] + .02)); ax.set_aspect(1 / np.cos(np.radians(36))); ax.tick_params(labelsize=8)
ax.plot([], [], 'o', c='C3', label='TFP > 0: warm side of the G peak')
ax.plot([], [], 'o', c='C0', label='TFP < 0: cold side of the G peak')
ax.plot([], [], 'o', mfc='w', mec='k', label=f'black edge: G >= {THR:.1f}')
ax.plot([], [], 'k--', lw=1, label='TFP = 0 (between red and blue dots)')
ax.plot([], [], 'k', lw=3.5, label='front line (TFP = 0 and G >= threshold, 50 km+)')
ax.plot([], [], color='0.6', lw=.6, label='isotherms (1 C)')
ax.legend(fontsize=7.2, loc='lower left', bbox_to_anchor=(0, -0.62), frameon=False)

# (e) 南北の断面
j = int(np.argmin(abs(K.LON - zx))); ok = np.isfinite(F[:, j]); la = K.LAT[ok]
ax1 = fig.add_subplot(gs[1, :3])
ax1.plot(la, F[ok, j], 'r-o', ms=3.5, lw=2, label='temperature (C, left axis)'); ax1.set_ylabel('temperature (C)', color='r')
ax2 = ax1.twinx(); ax2.plot(la, G[ok, j], 'k-o', ms=3.5, lw=1.6, label='G (right axis)'); ax2.set_ylabel('G (C per 100 km)')
ax2.axhline(THR, color='C3', ls=':', lw=1.3); ax2.text(la[0], THR + 1, f'threshold {THR:.1f}', color='C3', fontsize=9)
tf = TFP[ok, j]; cross = [k for k in range(len(la) - 1) if np.sign(tf[k]) != np.sign(tf[k + 1]) and max(G[ok, j][k], G[ok, j][k + 1]) >= THR and np.isfinite(tf[k] * tf[k + 1])]
for k in cross:
    y0 = la[k] + (la[k + 1] - la[k]) * tf[k] / (tf[k] - tf[k + 1])        # 2つの格子の値の比で、0になる位置を直線で求める
    if min(np.hypot(r['xy'][:, 0] / K.KX + 140 - K.LON[j], r['xy'][:, 1] / K.KY + 36 - y0).min() for r in runs) >= .05: continue      # 条件を満たした線だけ
    ax1.axvline(y0, color='k', lw=3, alpha=.6)
    ax2.annotate(f'front line here: {y0:.3f} N\n(between grid points {la[k]:.2f} and {la[k+1]:.2f} N;\n position from TFP values {tf[k]*1e3:+.2f} and {tf[k+1]*1e3:+.2f})',
                 (y0, np.nanmax(G[ok, j])), (y0 + .1, np.nanmax(G[ok, j]) * .72), fontsize=8.5, arrowprops=dict(arrowstyle='->'))
ax1.set_xlabel(f'latitude along {K.LON[j]:.2f} E  (south <-  -> north)'); ax1.grid(alpha=.3)
ax1.set_title(f'(e) North-south cross-section along {K.LON[j]:.2f} E: the line is drawn where G is largest (TFP = 0) = center of the packed isotherms', fontsize=10.5, loc='left', pad=14)
h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax1.legend(h1 + h2, l1 + l2, fontsize=8.5, loc='upper right')
fig.suptitle('How the grid method draws the front line (2023-12-15 21 JST)', fontsize=13, x=.02, ha='left')
fig.savefig(sys.argv[4], dpi=100, bbox_inches='tight')
print('runs', [(round(r['len_km']), round(r['G_mean'], 1), round(r['dv'], 1)) for r in runs], 'zoom', Z, 'col', K.LON[j], 'cross', cross)
