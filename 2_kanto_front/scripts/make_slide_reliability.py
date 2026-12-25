"""説明スライド用の図: 観測点を抜いた試し(助言①)とブートストラップ(助言②)。スライドで読める大きさの文字にする。
kanto_thinning.py・kanto_thinning_summary.py・kanto_bootstrap.py の結果を使う。
出力: <out>/slide_thinning.png(3328 × 1000)、slide_bootstrap.png(3328 × 1000)  スライドでは 1664 × 500 で表示
使い方: python3 make_slide_reliability.py <stations.csv> <data> <viewer> <標高タイルのフォルダ> <out>
"""
import sys, json, math
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import kanto_grid as K
from kanto_common import load_stations
from kanto_dem import load_dem
ST, D, VW, DEM, OUT = sys.argv[1:6]
plt.rcParams.update({'font.family': 'IPAGothic', 'font.size': 11.5, 'text.color': '#14213D', 'axes.labelcolor': '#3D4757', 'xtick.color': '#3D4757', 'ytick.color': '#3D4757', 'axes.edgecolor': '#5B6573'})
S = load_stations(ST); Z = np.load(f'{D}/thinning/maps.npz'); C = pd.read_csv(f'{D}/thinning/compare.csv'); C = C[C.thr == 'fixed'].set_index('set'); G = pd.read_csv(f'{D}/thinning/thinning_sets.csv').set_index('set').removed
_, sea, _, _ = load_dem(VW, DEM); m = json.load(open(f'{VW}/events.json')); Zm = 2 ** m['zoom']
SLO = (np.arange(sea.shape[1])[::4] / 256 + m['tx0']) / Zm * 360 - 180; SLA = np.degrees(np.arctan(np.sinh(math.pi * (1 - 2 * (np.arange(sea.shape[0])[::4] / 256 + m['ty0']) / Zm)))); SEA = sea[::4, ::4].astype(float)
W, H = 1664 / 104, 500 / 104          # 表示の1ポイント = 104/72 = 1.44 px。文字 14pt ≒ 20 px
EXT = [K.LON[0] - .025, K.LON[-1] + .025, K.LAT[0] - .025, K.LAT[-1] + .025]
fig, ax = plt.subplots(1, 4, figsize=(W, H), layout='constrained')
T = dict(base='今(60地点)', dense='密な所の6地点を抜く', sparse_in='疎な所の6地点(内側)', sparse='疎な所の6地点(端を含む)')
for a, (k, l) in zip(ax, T.items()):
    gone = [] if k == 'base' else G[k].split('、'); r = C.loc[k]
    im = a.imshow(np.where(Z[f'{k}|mask'], Z[f'{k}|fixed'], np.nan), origin='lower', extent=EXT, cmap='YlOrRd', vmin=0, vmax=130, aspect=1 / np.cos(np.radians(36)))
    a.contour(SLO, SLA, SEA, levels=[.5], colors='#5B6573', linewidths=1); a.set_xlim(*EXT[:2]); a.set_ylim(*EXT[2:]); a.set_xticks([]); a.set_yticks([])
    a.plot([S[n][1] for n in S if n not in gone], [S[n][0] for n in S if n not in gone], 'o', ms=2.6, color='#3D4757'); a.plot([S[n][1] for n in gone], [S[n][0] for n in gone], 'x', ms=10, mew=3, color='#14213D')
    a.set_title(f'{l}\n{int(r.n)}事例' + ('' if k == 'base' else f'・相関 {r.r:.2f}'), fontsize=15, fontweight='bold')
cb = fig.colorbar(im, ax=ax, shrink=.85, pad=.01); cb.set_label('事例数(格子ごと)', fontsize=14); cb.ax.tick_params(labelsize=13)
fig.savefig(f'{OUT}/slide_thinning.png', dpi=208, facecolor='white'); plt.close(fig)

B = pd.read_csv(f'{D}/bootstrap/bars.csv'); fig, ax = plt.subplots(1, 3, figsize=(W, H), layout='constrained', gridspec_kw=dict(width_ratios=[1, 1.45, 1.75]))
for a, k, t, hot in ((ax[0], 'month', '月ごとの割合 (%)', []), (ax[1], 'hour', '開始時刻ごとの割合 (%)', [0, 6, 7])):
    b = B[B.kind == k]; x = np.arange(len(b)); a.bar(x, b.value, width=.72, color=['#B9471A' if i in hot else '#8FB0CC' for i in x])
    a.errorbar(x, b.value, [(b.value - b.lo95).clip(0), (b.hi95 - b.value).clip(0)], fmt='none', ecolor='#14213D', capsize=6, lw=2.2, capthick=2.2)
    a.set_xticks(x, [f'{l}月' for l in b.label] if k == 'month' else [l.replace('時', '').split('〜')[0] + '〜' for l in b.label], fontsize=14); a.tick_params(axis='y', labelsize=14); a.set_ylim(0); a.set_title(t, fontsize=16, fontweight='bold')
ax[1].set_xlabel('時から3時間ごと', fontsize=14)
R = [('関東全体', '関東全体'), ('36.0°N以北', '36.0°N以北'), ('埼玉・東京の北部', '埼玉・東京北部'), ('東京湾の北岸〜千葉県北西部', '東京湾北岸〜千葉北西部'), ('東京・神奈川', '東京・神奈川'), ('千葉県東部・九十九里', '千葉東部・九十九里'), ('房総半島の南部', '房総南部')]
for j, (ty, c, l) in enumerate((('adv', '#B9471A', '暖気移流(冷たい側へ)'), ('ret', '#2F5D8A', '寒気移流(暖かい側へ)'))):
    b = B[B.kind == ty].set_index('label').loc[[r[0] for r in R]]; y = -np.arange(len(R)) - (j - .5) * .34
    ax[2].errorbar(b.value, y, xerr=[(b.value - b.lo95).clip(0), (b.hi95 - b.value).clip(0)], fmt='os'[j], ms=9, color=c, capsize=5, lw=2.4, capthick=2.2, label=l)
ax[2].set_yticks(-np.arange(len(R)), [r[1] for r in R], fontsize=14); ax[2].set_xlim(0, 9.5); ax[2].set_ylim(-len(R) + .4, 1.35); ax[2].tick_params(axis='x', labelsize=14); ax[2].set_title('地域ごとの速さ (km/h)', fontsize=16, fontweight='bold')
ax[2].legend(frameon=False, loc='upper right', ncol=2, fontsize=13.5, borderpad=0, handletextpad=.3, columnspacing=1)
for a in ax: a.spines[['top', 'right']].set_visible(False)
fig.savefig(f'{OUT}/slide_bootstrap.png', dpi=208, facecolor='white')
