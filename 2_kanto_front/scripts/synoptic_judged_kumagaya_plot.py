"""熊谷の上空の風速: ①判定した事例の高さごとの分布(線 = 中央値、帯 = 最小〜最大)、②全事例の1500〜2400 m 平均の分布と、勝浦の上空の南風の有無。
使い方: python3 synoptic_judged_kumagaya_plot.py <data> <出力png>"""
import sys
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'IPAGothic', 'font.size': 20, 'axes.edgecolor': '#7A8494'}); INK = '#13213C'; D = sys.argv[1]
P = pd.read_csv(f'{D}/synoptic_judged_profiles.csv.gz'); P = P[P.station == 'kumagaya']; J = pd.read_csv(f'{D}/synoptic_judged.csv').set_index('event').label; P['label'] = P.event.map(J)
fig, ax = plt.subplots(1, 2, figsize=(17, 7.6), constrained_layout=True); a = ax[0]
for n, l, c in (('局地前線ではない', ['局地前線ではない'], '#5E6A7B'), ('局地前線', ['局地前線だけ', '総観規模の前線の影響を受けた局地前線'], '#B8451A')):
    q = P[P.label.isin(l) & (P.z <= 2700)]; g = q.groupby('z').spd; a.fill_betweenx(g.median().index, g.min(), g.max(), color=c, alpha=.18, lw=0); a.plot(g.median(), g.median().index, color=c, lw=4, marker='o', ms=9, label=f'{n}({q.event.nunique()}事例)')
a.set_xlabel('熊谷の風速(m/s)'); a.set_ylabel('高さ(m)'); a.set_xlim(0, 32); a.set_ylim(200, 3250); a.legend(loc='upper left', frameon=False, fontsize=18, ncols=2, columnspacing=1.2); a.set_title('① 熊谷の上空の風速', fontsize=24, color=INK)
r = P[P.z.between(1500, 2400)].groupby('event').spd.mean(); v = pd.read_csv(f'{D}/synoptic_judged_features.csv').set_index('event').v_kat.reindex(r.index); ok = v.notna(); r, v = r[ok], v[ok]; b = np.arange(0, 28, 2)
ax[1].hist([r[v < 1.5], r[v >= 1.5]], b, stacked=True, color=['#5E6A7B', '#E0A184'], edgecolor='white', label=[f'勝浦の上空に南風なし({(v < 1.5).sum()}事例)', f'勝浦の上空に南風あり({(v >= 1.5).sum()}事例)'])
ax[1].plot([10, 10], [0, 35.5], color=INK, ls='--', lw=2); ax[1].set_ylim(0, 45); ax[1].legend(loc='upper right', frameon=False, fontsize=18); ax[1].set_xlabel('熊谷の風速、1500〜2400 mの平均(m/s)'); ax[1].set_ylabel('事例数'); ax[1].set_title(f'② 観測のある{len(r)}事例', fontsize=24, color=INK)
for x in ax: x.spines[['top', 'right']].set_visible(False)
fig.savefig(sys.argv[2], dpi=110, facecolor='white'); q = r[r < 10]; w = v.reindex(q.index)
print('両方弱い', sorted(q.index[w < 1.5])); print('熊谷だけ弱い', len(q[w >= 1.5]), sorted(set(q.index[w >= 1.5]) & set(J.index)), {e: J[e] for e in q.index[w >= 1.5] if e in J}); print('勝浦だけ南風なし', {e: J.get(e, '-') for e in r.index[(r >= 10) & (v < 1.5)]})
