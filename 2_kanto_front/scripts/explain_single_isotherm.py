"""今の不連続線と、F の大きさから決めた1本の温度の等温線(kanto_single_isotherm_test.py の A・B・C)の比べ(2026-12-28、ユーザーの質問)。左 = 離れが中央値に近い時刻、中 = 離れが上から10%の値に近い時刻、右 = 今の線があるのに等温線が条件を満たさない時刻(なければ、離れが大きい時刻)。
使い方: python3 explain_single_isotherm.py <hourly.pkl> <地点.csv> <data> <viewer> <標高タイル> <kanto_single_isotherm_test.py の出力.pkl> <出力.png> <A・B・C>"""
import sys, pickle
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.colors import ListedColormap
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_front_line as FL
from kanto_common import load_stations
from kanto_dem import load_dem
HP, SPT, D, VW, DEM, LP, OUT = sys.argv[1:8]; R = pickle.load(open(LP, 'rb')); E = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end']); h = pd.Timedelta('1h'); M = sys.argv[8]; C, W = [], []
away = lambda a, b: float(cKDTree(np.concatenate([m['xy'] for m in b])).query(a[0]['xy'])[0].mean())
for e in E.itertuples():
    for t in pd.date_range(e.start, e.end, freq='h'):
        if t not in R or not R[t]['now']: continue
        (C if R[t][M] else W).append((away(R[t][M], R[t]['now']) if R[t][M] else 0, e.event, t))
q = [c[0] for c in C]; pick = [min(C, key=lambda c: abs(c[0] - np.quantile(q, p))) for p in (.5, .9)]; w = W[len(W) // 2] if W else min(C, key=lambda c: abs(c[0] - np.quantile(q, .98))); print(len(C), len(W), pick, w)
P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = K.station_xy(S, N); mask = K.make_mask(xy); g = lambda t, k: np.array([P[n][k].get(t, np.nan) for n in N], float)
Z, sea, px, py = load_dem(VW, DEM); PX, PY = np.array([px(S[n][1]) for n in N]), np.array([py(S[n][0]) for n in N]); plt.rcParams.update({'font.family': 'IPAGothic', 'font.size': 14}); st = [pe.Stroke(linewidth=4, foreground='w'), pe.Normal()]
fig, axs = plt.subplots(1, 3, figsize=(16.5, 8.2)); fig.subplots_adjust(left=.006, right=.994, top=.84, bottom=.075, wspace=.03); X, Y = px(K.GX / K.KX + 140), py(K.GY / K.KY + 36)
for a, t, lab in ((axs[0], pick[0][2], f'No.{pick[0][1]}'), (axs[1], pick[1][2], f'No.{pick[1][1]}'), (axs[2], w[2], f'No.{w[1]}')):
    T = g(t, 'temp'); ws, wd = g(t, 'ws'), np.radians(g(t, 'wd')); V, U = -ws * np.cos(wd), -ws * np.sin(wd); V[ws == 0] = U[ws == 0] = 0; F, V, U = (FL.smooth(K.interp(xy, z, mask), FL.SIG) for z in (T, V, U)); H = FL.frontogenesis(F, V, U)
    a.imshow(sea.astype(float), cmap=ListedColormap(['#F6F4EE', '#D3E4F2']), extent=(0, Z.shape[1], Z.shape[0], 0), interpolation='nearest'); a.contourf(X, Y, H, levels=[0, 2, 5, 40], colors=['#E9E2F4', '#CBBBE4', '#A48BD0'], alpha=.75, zorder=1)
    now, iso = R[t]['now'], R[t][M]; c = iso[0]['c'] if iso else np.nan; a.contour(X, Y, F, levels=np.arange(-10, 25, 1), colors='#B9A48A', linewidths=.8, zorder=2)
    for m in now: p = m['xy']; a.plot(px(p[:, 0] / K.KX + 140), py(p[:, 1] / K.KY + 36), color='k', lw=5, zorder=4, solid_capstyle='round')
    for m in iso: p = m['xy']; a.plot(px(p[:, 0] / K.KX + 140), py(p[:, 1] / K.KY + 36), color='#E07A00', lw=5, zorder=5, solid_capstyle='round')
    for i in range(len(N)):
        if np.isfinite(T[i]) and 0 < PY[i]: a.text(PX[i], PY[i] - 6, f'{T[i]:.0f}', ha='center', va='bottom', fontsize=12, zorder=6, path_effects=st, clip_on=True)
    a.plot(PX, PY, 'o', ms=4, color='#5B6573', zorder=5); a.set_title(f'{lab} {t.year}年{t.month}月{t.day}日{t.hour}時\n' + (f'等温線 = {c:.1f} ℃' if iso else '等温線なし(条件を満たさない)'), loc='left', fontsize=17, color='#14213D'); a.set_xlim(px(138.8), px(140.98)); a.set_ylim(min(py(34.85), Z.shape[0]), py(36.95)); a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]; print(t, c, [round(m['len']) for m in now], [(round(m['len']), m['dt']) for m in iso], [m['dt'] for m in now])
fig.text(.006, .945, '今の不連続線と、F の大きさから決めた1本の温度の等温線', fontsize=23, color='#14213D'); fig.legend(handles=[plt.Line2D([], [], color='k', lw=5, label='今の線'), plt.Line2D([], [], color='#E07A00', lw=5, label=dict(A='F で重みをつけた平均気温の等温線', B='F の合計が一番大きい等温線', C='F が一番大きい格子の気温の等温線')[M]), plt.Rectangle((0, 0), 1, 1, color='#CBBBE4', label='F > 0(濃いほど強い)'), plt.Line2D([], [], color='#B9A48A', lw=1, label='等温線(1 ℃ごと)')], loc='lower left', ncol=4, frameon=False, fontsize=16, bbox_to_anchor=(0, 0)); fig.savefig(OUT, dpi=110, facecolor='white')
