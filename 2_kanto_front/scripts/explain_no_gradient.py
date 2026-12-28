"""③の温度傾度のしきい値(上位20% = 13.0 ℃/100 km)をなくすと、線がどこへ延びるかの例(2026-12-28、ユーザーの質問)。左の2枚 = 今の事例で延びる長さが中央値(32.5 km)に近い時刻、右 = しきい値をなくすと新しく加わる事例の、はさむ組の5 ℃以上の割合が中央値に近いもの。
使い方: python3 explain_no_gradient.py <hourly.pkl> <地点.csv> <data> <viewer> <標高タイル> <kanto_no_gradient_test.py の出力.pkl> <出力.png>"""
import sys, pickle
HP, SPT, D, VW, DEM, LP, OUT = sys.argv[1:8]; sys.argv = ['x', '', '', '', '', 'D']
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.colors import ListedColormap
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_front_line as FL, kanto_pair5_test as Q
from kanto_common import load_stations
from kanto_dem import load_dem
P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = K.station_xy(S, N); A, B = np.triu_indices(len(N), 1); k = Q.pairs(xy); A, B = A[k], B[k]; DS = np.hypot(*(xy[A] - xy[B]).T)
L = pd.read_pickle(LP); L = L[L.c >= 5]; G = {q: z for q, z in L.groupby(['t', 'g'])}; X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); X = X[X.excluded.isna()]
T = lambda t: np.array([P[n].temp.get(t, np.nan) for n in N], float)


def cross(p):   # 線と交わる組
    a, b, c, d = xy[A], xy[B], p[:-1], p[1:]; f = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]; r = (b - a)[:, None]; q = (d - c)[None]; o = c[None] - a[:, None]; den = f(r, q) + 1e-12; m, n = f(o, q) / den, f(o, r) / den
    return ((m >= 0) & (m <= 1) & (n >= 0) & (n <= 1)).any(1)


def split(t):   # しきい値なしの線を、今の線と重なる部分と延びた部分に分ける
    z = G.get((t, 0)); z1 = G.get((t, 1)); k0 = cKDTree(np.concatenate(z.xy.tolist())) if z is not None else None; new, old = [], [np.float64(p) for p in z.xy] if z is not None else []
    for p in (z1.xy if z1 is not None else []):
        p = np.float64(p); off = k0.query(p)[0] > 5 if k0 is not None else np.ones(len(p), bool); new += [p[max(i - 1, 0):j + 1] for i, j in FL.spans(off) if j - i >= 3]
    return old, new


C = []
for r in X.itertuples():
    for t in pd.date_range(r.start, r.end, freq='h'):
        if (t, 0) in G and (t, 1) in G:
            old, new = split(t); s = sum(map(FL.length, new))
            if new: C.append((abs(s - 32.5), r.event, t, np.concatenate(new).mean(0)))
C.sort(key=lambda c: (round(c[0]), c[2])); one = C[0]; two = next(c for c in C if np.hypot(*(c[3] - one[3])) > 60); print(one, two)
E, sea, px, py = load_dem(VW, DEM); PX, PY = np.array([px(S[n][1]) for n in N]), np.array([py(S[n][0]) for n in N]); plt.rcParams.update({'font.family': 'IPAGothic', 'font.size': 14}); st = [pe.Stroke(linewidth=4, foreground='w'), pe.Normal()]
W = pd.read_pickle(LP.replace('L.pkl', 'add.pkl')); q = []
for a, b in zip(W.start, W.end):
    for t in pd.date_range(a, b, freq='h'):
        if (t, 1) in G and (t, 0) not in G: p = np.float64(G[t, 1].xy.iloc[0]); m = cross(p); d = np.abs(T(t)[A] - T(t)[B]) / np.minimum(DS, 10) * 10; d = d[m & np.isfinite(d)]; q.append((abs((d >= 5).mean() - .35), t))
q.sort(); print(q[0], len(q)); fig, axs = plt.subplots(1, 3, figsize=(16.5, 8.2)); fig.subplots_adjust(left=.006, right=.994, top=.84, bottom=.075, wspace=.03)
for a, t, lab in ((axs[0], one[2], f'No.{one[1]}'), (axs[1], two[2], f'No.{two[1]}'), (axs[2], q[0][1], 'しきい値をなくすと加わる事例')):
    a.imshow(sea.astype(float), cmap=ListedColormap(['#F6F4EE', '#D3E4F2']), extent=(0, E.shape[1], E.shape[0], 0), interpolation='nearest'); a.contour(np.where(sea, -1, np.nan_to_num(E, nan=0)), levels=[200], colors='#C9BC98', linewidths=.6); old, new = split(t); Tt = T(t); d = np.abs(Tt[A] - Tt[B]) / np.minimum(DS, 10) * 10
    for L_, c in ((old, 'k'), (new, '#E07A00')):
        for p in L_: a.plot(px(p[:, 0] / K.KX + 140), py(p[:, 1] / K.KY + 36), color=c, lw=5, zorder=4, solid_capstyle='round')
    for j in np.flatnonzero(np.any([cross(p) for p in old + new], axis=0) & np.isfinite(d)):
        hi = round(d[j], 3) >= 5; a.plot(PX[[A[j], B[j]]], PY[[A[j], B[j]]], color='#C1121F' if hi else '#2A6FB0', lw=2.6, zorder=3)
    for i in range(len(N)):
        if np.isfinite(Tt[i]) and 0 < PY[i]: a.text(PX[i], PY[i] - 6, f'{Tt[i]:.0f}', ha='center', va='bottom', fontsize=12, zorder=6, path_effects=st, clip_on=True)
    a.plot(PX, PY, 'o', ms=4, color='#5B6573', zorder=5); a.set_title(f'{lab}\n{t.year}年{t.month}月{t.day}日{t.hour}時', loc='left', fontsize=17, color='#14213D'); a.set_xlim(px(138.8), px(140.98)); a.set_ylim(min(py(34.85), E.shape[0]), py(36.95)); a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]; print(t, lab, 'new', [round(FL.length(p)) for p in new])
fig.text(.006, .945, '温度傾度のしきい値をなくすと、気温差の小さい所まで線が延びる', fontsize=23, color='#14213D'); fig.legend(handles=[plt.Line2D([], [], color='k', lw=5, label='今の線'), plt.Line2D([], [], color='#E07A00', lw=5, label='しきい値をなくすと加わる線'), plt.Line2D([], [], color='#C1121F', lw=2.6, label='線をはさむ2地点 5 ℃以上'), plt.Line2D([], [], color='#2A6FB0', lw=2.6, label='5 ℃未満')], loc='lower left', ncol=4, frameon=False, fontsize=16, bbox_to_anchor=(0, 0)); fig.savefig(OUT, dpi=110, facecolor='white')
