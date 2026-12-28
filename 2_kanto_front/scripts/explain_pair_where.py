"""気温差の条件は満たすが、前線ラインをはさむ組では 5 ℃に達しない8事例で、5 ℃以上になった隣どうしの2地点はどこかを示す地図(2026-12-27、ユーザーの質問)。
赤 = 前線の期間中に 5 ℃以上、青 = 期間の外(同じ海からの風が続く間の、前線が出る前か消えた後)だけ 5 ℃以上。黒 = 期間中の毎時の前線ライン。数字は一番大きい組の気温差。
使い方: python3 explain_pair_where.py <hourly.pkl> <地点.csv> <data> <viewer> <標高タイル> <出力.png>"""
import sys, pickle
HP, SPT, D, VW, DEM, OUT = sys.argv[1:7]; sys.argv = ['x', '', '', '', '', 'D']
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
import kanto_grid as K, kanto_front_line as FL, kanto_profile_runs as PR, kanto_pair5_test as Q
from kanto_profile_eval import events
from kanto_common import load_stations
from kanto_dem import load_dem
EV = (703, 705, 734, 777, 798, 818, 838, 839); P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; nm = [n.split('（')[0] for n in N]; xy = K.station_xy(S, N); mask = K.make_mask(xy); A, B = np.triu_indices(len(N), 1); k = Q.pairs(xy); A, B = A[k], B[k]; d = np.hypot(*(xy[A] - xy[B]).T); G = PR.threshold(D); f = PR.flags(D); W = events((f.sea_cho | f.sea_tat).values, f.index, 1); X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']).set_index('event')
E, sea, px, py = load_dem(VW, DEM); PX, PY = np.array([px(S[n][1]) for n in N]), np.array([py(S[n][0]) for n in N]); plt.rcParams.update({'font.family': 'IPAGothic', 'font.size': 14}); st = [pe.Stroke(linewidth=4, foreground='w'), pe.Normal()]; fig, axs = plt.subplots(2, 4, figsize=(20, 12.6)); fig.subplots_adjust(left=.006, right=.994, top=.875, bottom=.05, wspace=.03, hspace=.2); fm = lambda t: f'{t.month}/{t.day} {t.hour}時'
for a, e in zip(axs.flat, EV):
    r = X.loc[e]; w = W[(W.start <= r.start) & (W.end >= r.end)].iloc[0]; H = pd.date_range(w.start, w.end, freq='h'); g = lambda c: np.array([P[n][c][~P[n].index.duplicated()].reindex(H).values for n in N], float).T; T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); V, U = (np.where(ws == 0, 0, -ws * h(wd)) for h in (np.cos, np.sin)); v = np.nan_to_num(np.abs(T[:, A] - T[:, B]) / np.minimum(d, 10) * 10, nan=-1).round(3); inn = np.asarray((H >= r.start) & (H <= r.end)); hi, ho = (v[inn] >= 5).any(0), (v[~inn] >= 5).any(0) & ~(v[inn] >= 5).any(0)
    a.imshow(sea.astype(float), cmap=ListedColormap(['#F6F4EE', '#D3E4F2']), extent=(0, E.shape[1], E.shape[0], 0), interpolation='nearest'); a.contour(np.where(sea, -1, np.nan_to_num(E, nan=0)), levels=[200], colors='#C9BC98', linewidths=.6); seg = lambda m: [[(PX[i], PY[i]), (PX[j], PY[j])] for i, j in zip(A[m], B[m])]
    for i in np.flatnonzero(inn):
        for m in FL.lines(*(K.interp(xy, z[i], mask) for z in (T, V, U)), [G], 50): q = m['xy']; a.plot(px(q[:, 0] / K.KX + 140), py(q[:, 1] / K.KY + 36), color='k', lw=1.8, alpha=.65, zorder=2)
    a.add_collection(LineCollection(seg(ho), colors='#2A6FB0', lw=4, zorder=3)); a.add_collection(LineCollection(seg(hi), colors='#C1121F', lw=5, zorder=4)); a.plot(PX, PY, 'o', ms=4, color='#5B6573', zorder=5)
    print(f'No.{e} 期間 {fm(r.start)}〜{fm(r.end)} 風 {fm(w.start)}〜{fm(w.end)}')
    for lab, mk, tm, c in (('期間中', hi, inn, '#C1121F'), ('期間外', ho, ~inn, '#2A6FB0')):
        z = v[tm]; hh = H[tm]
        for n_, j in enumerate(np.flatnonzero(mk)[np.argsort(-z[:, mk].max(0))][:4]):
            q = z[:, j]; print(f'   {lab} {nm[A[j]]}−{nm[B[j]]} {q.max():.1f} ({fm(hh[q.argmax()])}) {(q >= 5).sum()}時間 {fm(hh[q >= 5][0])}〜{fm(hh[q >= 5][-1])}')
            if n_ == 0 and (lab == '期間中' or not hi.any()): a.annotate(f'{nm[A[j]]}−{nm[B[j]]}\n{q.max():.1f} ℃({fm(hh[q.argmax()])})', ((PX[A[j]] + PX[B[j]]) / 2, (PY[A[j]] + PY[B[j]]) / 2), xytext=(20 if S[N[A[j]]][1] < 139.4 else -14, 16), textcoords='offset points', ha='left' if S[N[A[j]]][1] < 139.4 else 'right', color=c, fontsize=16, zorder=7, path_effects=st)
        if len(z) and (z >= 5).any(): hz = hh[(z >= 5).any(1)]; print('    ', lab, '5℃以上の時刻のうち、期間に一番近いもの', fm(min(hz, key=lambda t: max(r.start - t, t - r.end))))
        print('   ', lab, '組の数', mk.sum(), ' 5℃以上の時刻', int((z >= 5).any(1).sum()) if len(z) else 0)
    a.set_title(f'No.{e}  {r.start.year}年{fm(r.start)}〜{fm(r.end)}', loc='left', fontsize=18, color='#14213D', pad=7); a.set_xlim(px(138.8), px(140.98)); a.set_ylim(min(py(34.85), E.shape[0]), py(36.95)); a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]
fig.text(.006, .955, '前線の所では 5 ℃未満の8事例で、5 ℃以上になった2地点', fontsize=25, color='#14213D'); fig.text(.006, .922, '題名の日時 = 前線の期間。海からの風が続く間に調べた', fontsize=16, color='#5B6573'); fig.legend(handles=[plt.Line2D([], [], color='#C1121F', lw=5, label='前線の期間中に 5 ℃以上'), plt.Line2D([], [], color='#2A6FB0', lw=4, label='前線の期間の外だけ 5 ℃以上'), plt.Line2D([], [], color='k', lw=1.8, alpha=.65, label='前線ライン(期間中の毎時)'), plt.Line2D([], [], color='#C9BC98', lw=1.2, label='標高200 m')], loc='lower left', ncol=4, frameon=False, fontsize=16, bbox_to_anchor=(0, 0)); fig.savefig(OUT, dpi=90, facecolor='white')
