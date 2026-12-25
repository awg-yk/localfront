"""説明図: 1つの格子の移動速度と分類(暖気移流・停滞・寒気移流)が決まるまで。実例 = 2023-12-15 の事例、35.60°N 140.15°E(千葉市付近)の格子。スタート地点の格子・1時間。
使い方: python3 explain_speed_cell.py <hourly.pkl> <stations.csv> <data> <viewer> <標高タイル> <出力.png>
"""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_speed as KS, kanto_speed_map as M
from kanto_speed_cells import cell_events
from kanto_dem import load_dem
plt.rcParams['font.family'] = 'IPAGothic'
HP, SP, D, VW, DEM, OUT = sys.argv[1:7]; LA, LO, EV = 35.5, 139.45, 245; RED, BLU, PUR, INK = '#B8451A', '#2B5C8A', '#6A51A3', '#13213C'
M.init(HP, SP, D)
ll = lambda p: (p[:, 0] / K.KX + 140, p[:, 1] / K.KY + 36); H = pd.date_range(*pd.read_csv(f'{D}/speed_spans.csv').set_index('event').loc[EV, ['start', 'end']], freq='h'); ST = [KS.hour_state(t) for t in H]; s = {}; F = None
for A0, B0, t in zip(ST[:-1], ST[1:], H):
    if not (A0 and B0): continue
    ok = np.isfinite(A0['n']).all(1); d, j = cKDTree(B0['P']).query(A0['P'][ok], distance_upper_bound=40.); m = np.isfinite(d)
    pa_, pb_ = A0['P'][ok][m], B0['P'][j[m]]; v = -((pb_ - pa_) * A0['n'][ok][m]).sum(1); x, y = ll(pa_); c = np.flatnonzero((np.round(y / .05) == round(LA / .05)) & (np.round(x / .05) == round(LO / .05)))
    if not len(c): continue
    s[t] = float(np.median(v[c])); i_ = c[np.argsort(v[c])[len(c) // 2]]
    if F is None: F = (A0, B0, pa_, pb_, i_, s[t], t)
s = pd.Series(s); a, b, pa, pb, i, km, T0 = F; print(s)
C = cell_events(D); q = C[(C.lat == LA) & (C.lon == LO)]; v0 = float(q[q.event == EV].v.iloc[0]); print(q.type.value_counts().to_dict(), v0)

fig, ax = plt.subplots(1, 3, figsize=(19, 7.6), gridspec_kw=dict(width_ratios=[1.05, .8, 1.25]), layout='constrained')
E, sea, px, py = load_dem(VW, DEM); A = ax[0]; X = lambda p: (px(ll(p)[0]), py(ll(p)[1]))
A.imshow(np.where(sea, 1., 0.), cmap=matplotlib.colors.ListedColormap(['#F3F0E8', '#C9DDEF']), extent=(0, E.shape[1], E.shape[0], 0))
A.plot(*X(a['P']), '.', ms=9, color='#8A94A3'); A.plot(*X(b['P']), '.', ms=9, color=INK)
A.add_patch(plt.Rectangle((px(LO - .025), py(LA + .025)), px(LO + .025) - px(LO - .025), py(LA - .025) - py(LA + .025), fc='#FFD54A', ec=INK, lw=2, alpha=.85, zorder=4))
p, r = X(pa[i:i + 1]), X(pb[i:i + 1]); A.annotate('', (r[0][0], r[1][0]), (p[0][0], p[1][0]), arrowprops=dict(arrowstyle='-|>', color=RED, lw=3.5, mutation_scale=26, shrinkA=0, shrinkB=0), zorder=5)
A.text(px(LO + .035), py(LA + .012), f'1時間で {km:.1f} km', color=RED, fontsize=20, va='center', bbox=dict(fc='white', ec='none', alpha=.85, pad=3), zorder=6)
A.set_xlim(px(LO - .28), px(LO + .28)); A.set_ylim(py(LA - .19), py(LA + .24)); A.set_xticks([]); A.set_yticks([])
from matplotlib.lines import Line2D
A.legend([Line2D([], [], color='#8A94A3', lw=4), Line2D([], [], color=INK, lw=4), plt.Rectangle((0, 0), 1, 1, fc='#FFD54A', ec=INK)], [f'{T0.hour}時の前線', f'{T0.hour + 1}時の前線', '調べる格子'], fontsize=17, loc='upper left', framealpha=.95)
A.set_title('① 次の1時間でどれだけ動くかを測る', fontsize=23, color=INK, pad=14); A.set_xlabel(f'冷たい側へ {km:.1f} km → 時速 {km:.1f} km', fontsize=20, color=INK, labelpad=12)

B = ax[1]; B.axis('off'); B.set_xlim(0, 1); B.set_ylim(0, 1); B.set_title('② この事例の速度を1つに決める', fontsize=23, color=INK, pad=14)
for k, (t, v) in enumerate(s.items()):
    yy = .86 - .13 * k; B.text(.06, yy, f'{t.hour}時 → {(t.hour + 1) % 24}時', fontsize=22, color=INK, va='center'); B.text(.95, yy, f'{v:+.1f} km/h', fontsize=24, color=INK, ha='right', va='center'); B.plot([.04, .97], [yy - .065] * 2, color='#C9CED6', lw=1)
B.annotate('', (.5, .46), (.5, .58), arrowprops=dict(arrowstyle='-|>', color=INK, lw=3, mutation_scale=26)); B.text(.55, .52, '真ん中の値', fontsize=20, color=INK, va='center')
B.text(.5, .37, f'{v0:+.1f} km/h', fontsize=36, color=RED, ha='center', va='center'); assert v0 >= 2 and km >= 2, '例は暖気移流の格子にする'; B.text(.5, .22, '+2 km/h 以上なので', fontsize=20, color=INK, ha='center', va='center')
B.text(.5, .1, '暖気移流', fontsize=30, color='white', ha='center', va='center', bbox=dict(boxstyle='round,pad=.35', fc=RED, ec='none'))

Z = ax[2]; Z.set_title(f'③ この格子を通った{len(q)}事例をすべて分ける', fontsize=23, color=INK, pad=14); L = 16
for lo, hi, col in ((-L, -2, BLU), (-2, 2, PUR), (2, L, RED)): Z.axvspan(lo, hi, color=col, alpha=.1, lw=0)
top = {}
for r in q.sort_values('v').itertuples():
    k = int(np.floor(np.clip(r.v, -L + .01, L - .01))); top[k] = top.get(k, 0) + 1
    Z.plot(k + .5, top[k], 'o', ms=13, color=dict(adv=RED, stall=PUR, ret=BLU)[r.type], mec='#FFD54A' if r.event == EV else 'white', mew=4 if r.event == EV else 1, zorder=4 if r.event == EV else 3)
H = max(top.values()); Z.set_ylim(0, H * 1.62); Z.set_xlim(-L, L); Z.set_yticks([]); Z.set_xticks([-15, -10, -5, -2, 2, 5, 10, 15]); Z.tick_params(labelsize=16); Z.spines[['top', 'right', 'left']].set_visible(False)
for ty, xx, nm, col in (('ret', -9, '寒気移流', BLU), ('stall', 0, '停滞', PUR), ('adv', 9, '暖気移流', RED)):
    g = q[q.type == ty]; Z.text(xx, H * 1.52, nm, fontsize=21, color=col, ha='center', va='center'); Z.text(xx, H * 1.37, f'{len(g)}事例', fontsize=20, color=INK, ha='center', va='center')
    if ty != 'stall': Z.text(xx, H * 1.22, f'真ん中の値 {g.v.abs().median():.1f} km/h', fontsize=18, color=INK, ha='center', va='center')
Z.set_xlabel('各事例の速度(km/h)。1つの丸 = 1事例、黄色の縁 = ②の事例', fontsize=18, color=INK, labelpad=10); print('範囲外', (q.v.abs() > L).sum())
fig.savefig(OUT, dpi=110, facecolor='white')
