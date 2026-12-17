"""風の条件を「前線に直角な収束 >= 2 m/s」に変えると加わる線(南風成分の差は2 m/s未満)を、代表の時刻の地図で示す。
黒線 = 今の条件(上位5%・50 km・南風成分の差 >= 2 m/s)を満たす線、色線 = 加わる線(色は暖かい側の向き)。
使い方: python3 kanto_orientation_maps.py <hourly.pkl> <地点表CSV> <データフォルダ> <ビューアのフォルダ(map.jpg, events.json)> <出力PNG> <時刻...>
"""
import sys, json, math, pickle
import numpy as np, pandas as pd
from scipy.interpolate import RegularGridInterpolator
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
import kanto_grid as K
from kanto_common import load_stations

A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); D, VW, OUT = sys.argv[3], sys.argv[4], sys.argv[5]
times = [pd.Timestamp(x) for x in sys.argv[6:]]
names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
THR = float(np.load(f'{D}/nm_runs.npz')['thrs'][1])
M = json.load(open(f'{VW}/events.json')); img = Image.open(f'{VW}/map.jpg')
z = 2 ** M['zoom']
def lon_of(px): return (M['tx0'] + px / 256) / z * 360 - 180
def lat_of(py): return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (M['ty0'] + py / 256) / z))))
EXT = [lon_of(0), lon_of(M['w']), lat_of(M['h']), lat_of(0)]
COL = {'北': '#7b3fb5', '東': '#d9480f', '西': '#0b7a75', '南': '#b8860b'}
LAB = {'北': 'warm side N', '東': 'warm side E', '西': 'warm side W', '南': 'warm side S'}

def state(t):
    T = np.array([A[n].temp.get(t, np.nan) for n in names]); ws = np.array([A[n].ws.get(t, np.nan) for n in names])
    wd = np.array([A[n].wd.get(t, np.nan) for n in names])
    u = -ws * np.sin(np.radians(wd)); v = -ws * np.cos(np.radians(wd)); u[ws == 0] = 0; v[ws == 0] = 0
    F = K.interp(xy, T, mask); G, TFP, nx, ny = K.gradients(F); U = K.interp(xy, u, mask); V = K.interp(xy, v, mask)
    ax = (K.GY[:, 0], K.GX[0]); I = lambda a: RegularGridInterpolator(ax, a, bounds_error=False, fill_value=np.nan)
    UI, VI, NX, NY = I(U), I(V), I(np.nan_to_num(nx)), I(np.nan_to_num(ny))
    lines = []
    for r in K.front_runs(G, TFP, nx, ny, V, THR, 50):
        p = r['xy']; n = np.c_[NX(p[:, ::-1]), NY(p[:, ::-1])]; w = p + 15 * n; c = p - 15 * n
        dvec = np.array([np.nanmean(UI(w[:, ::-1]) - UI(c[:, ::-1])), np.nanmean(VI(w[:, ::-1]) - VI(c[:, ::-1]))])
        nm = np.nanmean(n, 0); nm /= np.hypot(*nm); conv = -(dvec @ nm)
        az = (math.degrees(math.atan2(nm[0], nm[1])) + 360) % 360; warm = '北東南西'[int(((az + 45) % 360) // 90)]
        kind = 'cur' if r['dv'] >= 2 else ('new' if conv >= 2 else None)
        if kind: lines.append(dict(p=p, kind=kind, warm=warm, dvs=r['dv'], conv=conv, L=r['len_km']))
    return T, u, v, F, lines

n = len(times); nc = 3; nr = math.ceil(n / nc)
fig, axs = plt.subplots(nr, nc, figsize=(5.0 * nc, 6.2 * nr))
for a, t in zip(np.ravel(axs), times):
    T, u, v, F, lines = state(t)
    a.imshow(img, extent=EXT, zorder=0)
    lo, hi = np.nanpercentile(F, [2, 98])
    cf = a.contourf(K.LON, K.LAT, F, levels=np.linspace(lo, hi, 15), cmap='RdYlBu_r', alpha=0.55, extend='both', zorder=1)
    lon = xy[:, 0] / K.KX + 140; lat = xy[:, 1] / K.KY + 36
    a.quiver(lon, lat, u, v, scale=90, width=0.004, color='#222', zorder=4)
    txt = []
    for L in lines:
        lo_, la_ = L['p'][:, 0] / K.KX + 140, L['p'][:, 1] / K.KY + 36
        if L['kind'] == 'cur': a.plot(lo_, la_, color='k', lw=3.2, zorder=5)
        else:
            a.plot(lo_, la_, color='white', lw=5.5, zorder=5); a.plot(lo_, la_, color=COL[L['warm']], lw=3.2, zorder=6)
            txt.append(f"{LAB[L['warm']]}: {L['L']:.0f} km, S-diff {L['dvs']:+.1f}, conv {L['conv']:+.1f} m/s")
    a.set_xlim(139.0, 141.0); a.set_ylim(34.9, 37.2); a.set_aspect(1 / math.cos(math.radians(36)))
    a.set_title(f'{t:%Y-%m-%d %H:%M} JST', fontsize=11)
    a.text(0.02, 0.02, '\n'.join(txt[:3]), transform=a.transAxes, fontsize=7.5, va='bottom',
           bbox=dict(facecolor='white', alpha=0.85, edgecolor='none'), zorder=7)
    plt.colorbar(cf, ax=a, shrink=0.6, label='temperature (°C)', format='%.0f')
    a.tick_params(labelsize=8)
for a in np.ravel(axs)[n:]: a.axis('off')
fig.suptitle('Lines added if the wind test were convergence ≥ 2 m/s (coloured) vs. current lines (black)', fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.97]); fig.savefig(OUT, dpi=110)
