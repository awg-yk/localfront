"""1つの格子で、1つの事例が 暖気移流 → 停滞 → 寒気移流 と変わる実例の図(スタート地点の格子・1時間)。
使い方: python3 explain_cell_phases.py <hourly.pkl> <stations.csv> <data> <出力.png> <事例> <緯度> <経度> <場所の名前>
"""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_speed as KS, kanto_speed_map as M
plt.rcParams['font.family'] = 'IPAGothic'; INK = '#13213C'; COL = dict(adv='#B8451A', stall='#6A51A3', ret='#2B5C8A'); NM = dict(adv='暖気移流', stall='停滞', ret='寒気移流')
HP, SP, D, OUT, EV, LA, LO, NAME = sys.argv[1:9]; EV, LA, LO = int(EV), float(LA), float(LO); M.init(HP, SP, D)
e = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end']).set_index('event').loc[EV]; H = pd.date_range(e.start, e.end, freq='h'); st = [KS.hour_state(t) for t in H]; R = []
for A, B, t in zip(st[:-1], st[1:], H):
    if not (A and B): continue
    ok = np.isfinite(A['n']).all(1); d, j = cKDTree(B['P']).query(A['P'][ok], distance_upper_bound=40.); m = np.isfinite(d)
    if m.sum() < KS.NMIN: continue
    pa, n = A['P'][ok][m], A['n'][ok][m]; v = -((B['P'][j[m]] - pa) * n).sum(1)
    q = (np.round((pa[:, 1] / K.KY + 36) / .05) == round(LA / .05)) & (np.round((pa[:, 0] / K.KX + 140) / .05) == round(LO / .05))
    if q.any(): R.append((t, float(np.median(v[q]))))
print(R, 'median', np.median([v for _, v in R])); ty = lambda v: 'adv' if v >= 2 else 'ret' if v <= -2 else 'stall'
fig, x = plt.subplots(figsize=(12.5, 7.6)); L = max(abs(v) for _, v in R) * 1.3; n = len(R)
x.axhspan(-2, 2, color=COL['stall'], alpha=.1, lw=0); x.axhline(0, color=INK, lw=1.5)
for i, (t, v) in enumerate(R):
    c = COL[ty(v)]
    if abs(v) >= .35: x.annotate('', (i, v), (i, 0), arrowprops=dict(arrowstyle='-|>', color=c, lw=6, mutation_scale=30, shrinkA=0, shrinkB=0), zorder=4)
    else: x.plot(i, 0, 'o', ms=14, color=c, zorder=4)
    x.text(i, (v if abs(v) >= .35 else 0) + (.45 if v >= 0 else -.45), f'{v:+.1f}', ha='center', va='bottom' if v >= 0 else 'top', fontsize=22, color=INK)
for y, s in ((L * .97, '冷たい側へ'), (-L * .97, '暖かい側へ')): x.text(-.62, y, s, fontsize=20, color=INK, va='top' if y > 0 else 'bottom')
x.text(n - .42, 0, '±2 km/h', fontsize=18, color=COL['stall'], va='bottom', ha='right')
k = 0
while k < n:
    j = k
    while j + 1 < n and ty(R[j + 1][1]) == ty(R[k][1]): j += 1
    x.text((k + j) / 2, -L * 1.36, NM[ty(R[k][1])], fontsize=25, color='white', ha='center', va='center', bbox=dict(boxstyle='round,pad=.35', fc=COL[ty(R[k][1])], ec='none')); k = j + 1
x.set_xticks(range(n)); x.set_xticklabels([f'{t.hour}時' for t, _ in R], fontsize=22, color=INK); x.set_xlim(-.65, n - .4); x.set_ylim(-L, L); x.set_yticks([]); x.spines[['top', 'right', 'left']].set_visible(False); x.tick_params(length=0)
x.set_title(f'{NAME}の格子での、次の1時間の動き(km/h)\n{R[0][0].year}年{R[0][0].month}月{R[0][0].day}日〜の1事例', fontsize=24, color=INK, pad=12)
fig.savefig(OUT, dpi=130, facecolor='white', bbox_inches='tight', pad_inches=.2)
