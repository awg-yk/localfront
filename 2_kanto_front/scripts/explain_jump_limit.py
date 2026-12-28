"""前線ラインが飛ぶのを、等温線の温度の差で除くか、距離で除くかの比べ(2026-12-28、ユーザーの案)。左 = 続く2時刻で、選んだ等温線の温度の差と線の離れ(331事例の期間中、線の点から1時間前の線までの距離の中央値)。中・右 = 20 km を超えて離れた線を除き、20 km以内で前線形成関数の合計が一番大きい等温線を選び直した例。
使い方: python3 explain_jump_limit.py <hourly.pkl> <地点.csv> <data> <viewer> <標高タイル> <候補の等温線.pkl> <出力.png>  候補.pkl = {時刻: [(合計×100, 温度, 線の点, 5 ℃以上の組と交わるか), …]}"""
import sys, pickle
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.colors import ListedColormap
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_front_line as FL
from kanto_common import load_stations
from kanto_dem import load_dem
HP, SPT, D, VW, DEM, CP, OUT = sys.argv[1:8]; C = pickle.load(open(CP, 'rb')); E = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end']); best = lambda q: max(q, key=lambda z: z[0]); away = lambda p, q: float(np.median(cKDTree(p).query(q)[0])); h1 = pd.Timedelta('1h'); X = []
for e in E.itertuples():
    for t in pd.date_range(e.start + h1, e.end, freq='h'):
        if C[t] and C[t - h1]:
            a, b = best(C[t - h1]), best(C[t])
            if a[3] and b[3]: X.append((abs(b[1] - a[1]), away(a[2], b[2])))
X = np.array(X); far = X[:, 1] > 20; hot = X[:, 0] >= 2.5; print(len(X), '20 km超', far.sum(), '温度差2.5未満', (far & ~hot).sum(), '温度差2.5以上で20 km以内', (hot & ~far).sum())
P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = K.station_xy(S, N); mask = K.make_mask(xy); g = lambda t, k: np.array([P[n][k].get(t, np.nan) for n in N], float); Z, sea, px, py = load_dem(VW, DEM); PX, PY = np.array([px(S[n][1]) for n in N]), np.array([py(S[n][0]) for n in N])
plt.rcParams.update({'font.family': 'IPAGothic', 'font.size': 15}); st = [pe.Stroke(linewidth=4, foreground='w'), pe.Normal()]; INK, RED = '#14213D', '#C4372B'; fig = plt.figure(figsize=(17.5, 8.2)); a = fig.add_axes([.045, .16, .27, .655]); r = np.random.default_rng(0).uniform(-.17, .17, len(X)); a.scatter(np.minimum(X[~far, 0], 8) + r[~far], X[~far, 1], s=9, color='#9AA5B1', lw=0); a.scatter(np.minimum(X[far, 0], 8) + r[far], X[far, 1], s=16, color=RED, lw=0); a.axhline(20, color=INK, lw=1.6); a.axvline(2.25, color=INK, lw=1.6, ls='--'); a.set(xlim=(-.4, 8.4), ylim=(0, 125), xlabel='選んだ等温線の温度の差(℃)', ylabel='1時間前の線からの離れ(km)'); [a.spines[s].set_visible(False) for s in ('top', 'right')]
a.text(1.0, 118, f'{(far & ~hot).sum()}回', color=RED, fontsize=20, ha='center', va='top'); a.text(5.3, 118, f'{(far & hot).sum()}回', color=RED, fontsize=20, ha='center', va='top'); a.text(8.35, 21, '20 km', ha='right', va='bottom', color=INK); a.set_title('温度の差が小さくても、大きく飛ぶ', loc='left', fontsize=18, color=INK, pad=12)
for x0, no, t in ((.335, 317, '2024-11-29 01:00'), (.67, 138, '2016-03-04 01:00')):
    t = pd.Timestamp(t); a = fig.add_axes([x0, .075, .325, .75]); T = g(t, 'temp'); Ts = FL.smooth(K.interp(xy, T, mask), FL.SIG); pv, b = best(C[t - h1]), best(C[t]); q = [z for z in C[t] if z[3] and away(pv[2], z[2]) <= 20]; k = best(q) if q else None; print(no, pv[1], b[1], away(pv[2], b[2]), k and (k[1], k[0] / b[0]))
    a.imshow(sea.astype(float), cmap=ListedColormap(['#F6F4EE', '#D3E4F2']), extent=(0, Z.shape[1], Z.shape[0], 0), interpolation='nearest'); a.contour(px(K.GX / K.KX + 140), py(K.GY / K.KY + 36), Ts, levels=np.arange(-10, 25, 1), colors='#B9A48A', linewidths=.8, zorder=2); dr = lambda p, **w: a.plot(px(p[:, 0] / K.KX + 140), py(p[:, 1] / K.KY + 36), **w)
    dr(pv[2], color='#8A94A0', lw=5, zorder=3); dr(b[2], color=RED, lw=4, ls=(0, (3, 1.6)), zorder=5); k and dr(k[2], color='k', lw=5, zorder=4)
    for i in range(len(N)):
        if np.isfinite(T[i]) and PY[i] > 0: a.text(PX[i], PY[i] - 6, f'{T[i]:.0f}', ha='center', va='bottom', fontsize=12, zorder=6, path_effects=st, clip_on=True)
    a.plot(PX, PY, 'o', ms=4, color='#5B6573', zorder=5); a.set_title(f'No.{no} {t.year}年{t.month}月{t.day}日{t.hour}時\n{pv[1]:.1f} → {b[1]:.1f} ℃で {away(pv[2], b[2]):.0f} km 飛ぶ', loc='left', fontsize=17, color=INK); a.set_xlim(px(138.8), px(140.98)); a.set_ylim(min(py(34.85), Z.shape[0]), py(36.95)); a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]
fig.text(.012, .945, '線が大きく飛ぶ時刻は、温度の差ではなく距離で見分ける', fontsize=24, color=INK); L2 = plt.Line2D; fig.legend(handles=[L2([], [], color='#8A94A0', lw=5, label='1時間前の線'), L2([], [], color=RED, lw=4, ls=(0, (3, 1.6)), label='今の決まりで選ぶ線(除く)'), L2([], [], color='k', lw=5, label='20 km以内で選び直した線')], loc='lower right', ncol=3, frameon=False, fontsize=16, bbox_to_anchor=(.995, 0)); fig.savefig(OUT, dpi=110, facecolor='white')
