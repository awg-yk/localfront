"""温度傾度の考え方を、実例(2023-12-15 21時JST)の図で説明する。
左: 観測点の気温 → 補間した気温場 → 前線ライン(TFP=0 の線のうち G>=22.6 の部分)。1つのセルでの差分と、風の差を測る2点(±15 km)も示す。
右: 東経140.0°に沿った南北の断面。観測点の気温(点)、補間した気温(線)、温度傾度 G と しきい値。
使い方: python3 explain_gradient.py <hourly.pkl> <stations.csv> <出力png>
"""
import sys, pickle, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import kanto_grid as K, kanto_grid_detect as D
from kanto_front_hourly import load_stations

A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2])
names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
t = pd.Timestamp('2023-12-15 21:00')
T = np.array([A[n].temp.get(t, np.nan) for n in names]); ws = np.array([A[n].ws.get(t, np.nan) for n in names]); wd = np.array([A[n].wd.get(t, np.nan) for n in names])
Vs = -ws * np.cos(np.radians(wd)); Vs[ws == 0] = 0
F = K.interp(xy, T, mask); G, TFP, nx, ny = K.gradients(F); V = K.interp(xy, Vs, mask)
runs = [r for r in K.front_runs(G, TFP, nx, ny, V, D.G_THR, D.L_MIN) if r['dv'] >= D.DV_MIN]
lon = np.array([S[n][1] for n in names]); lat = np.array([S[n][0] for n in names])

fig = plt.figure(figsize=(15, 7.5)); ax = fig.add_axes([0.04, 0.08, 0.40, 0.84]); ax2 = fig.add_axes([0.54, 0.55, 0.43, 0.37]); ax3 = fig.add_axes([0.54, 0.08, 0.43, 0.37])
LONg, LATg = np.meshgrid(K.LON, K.LAT)
m = ax.pcolormesh(LONg, LATg, F, cmap='RdYlBu_r', shading='nearest'); plt.colorbar(m, ax=ax, shrink=0.7, label='interpolated temperature (C)')
ax.scatter(lon, lat, c=T, cmap='RdYlBu_r', vmin=np.nanmin(F), vmax=np.nanmax(F), s=40, edgecolor='k', zorder=3)
for r in runs:
    p = r['xy']; ax.plot(p[:, 0] / K.KX + 140, p[:, 1] / K.KY + 36, 'k-', lw=3, zorder=4)
    mid = len(p) // 2; n = np.array([nx[np.argmin(abs(K.LAT - (p[mid, 1] / K.KY + 36))), np.argmin(abs(K.LON - (p[mid, 0] / K.KX + 140)))], ny[np.argmin(abs(K.LAT - (p[mid, 1] / K.KY + 36))), np.argmin(abs(K.LON - (p[mid, 0] / K.KX + 140)))]])
    c = p[mid]; w = c + 15 * n; k = c - 15 * n
    ax.plot([k[0] / K.KX + 140, w[0] / K.KX + 140], [k[1] / K.KY + 36, w[1] / K.KY + 36], 'm-', lw=1.5, zorder=5)
    ax.scatter([w[0] / K.KX + 140, k[0] / K.KX + 140], [w[1] / K.KY + 36, k[1] / K.KY + 36], c='m', s=60, marker='D', zorder=5)
    ax.annotate('wind difference measured\n15 km each side of the line', (w[0] / K.KX + 140, w[1] / K.KY + 36), (139.95, 34.97), color='m', fontsize=9, arrowprops=dict(arrowstyle='->', color='m'))
    break
ax.plot([], [], 'k-', lw=3, label='front line (TFP=0, G>=22.6 C/100km, >=50 km)'); ax.legend(loc='upper right', fontsize=7)
# 差分を示すセル
i, j = np.argmin(abs(K.LAT - 35.6)), np.argmin(abs(K.LON - 139.9))
ax.plot([K.LON[j - 1], K.LON[j + 1]], [K.LAT[i]] * 2, 'g-', lw=2); ax.plot([K.LON[j]] * 2, [K.LAT[i - 1], K.LAT[i + 1]], 'g-', lw=2)
ax.annotate('one cell: temperature difference\nbetween its two neighbors (about 10 km)', (K.LON[j], K.LAT[i]), (139.1, 36.95), color='g', fontsize=9, arrowprops=dict(arrowstyle='->', color='g'))
ax.set_xlim(139, 141); ax.set_ylim(34.9, 37.2); ax.set_aspect(1 / np.cos(np.radians(36))); ax.set_title('2023-12-15 21 JST: stations (dots), interpolated field, front line', fontsize=10)

# 断面 東経140.0°
j0 = np.argmin(abs(K.LON - 140.0)); lat_s = K.LAT; Fs = F[:, j0]; Gs = G[:, j0]
ax2.plot(lat_s, Fs, 'r-', label='interpolated (lon 140.0E)'); near = abs(lon - 140.0) <= 0.35
ax2.scatter(lat[near], T[near], c='k', zorder=3, label='stations within 0.35 deg of 140.0E')
ax2.set_ylabel('temperature (C)'); ax2.legend(fontsize=8); ax2.set_xlim(34.9, 37.2); ax2.set_title('north-south cross-section', fontsize=10)
ax3.plot(lat_s, Gs, 'b-'); ax3.axhline(D.G_THR, color='b', ls='--'); ax3.text(34.95, D.G_THR + 1, f'threshold {D.G_THR} C/100km (= {D.G_THR / 5:.1f} C per 20 km)', color='b', fontsize=9)
ax3.set_ylabel('temperature gradient G (C/100 km)'); ax3.set_xlabel('latitude'); ax3.set_xlim(34.9, 37.2)
fig.savefig(sys.argv[3], dpi=90)
