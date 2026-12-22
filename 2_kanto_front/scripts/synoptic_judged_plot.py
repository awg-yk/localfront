"""ユーザーの判定(局地前線20・局地前線ではない10・総観規模の前線15)と、全226事例の勝浦の上空の南風(ウィンドプロファイラ、394〜985 m、期間の中央値)の図。
使い方: python3 synoptic_judged_plot.py <data> <出力png>"""
import sys
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'IPAGothic', 'font.size': 19, 'axes.edgecolor': '#7A8494'}); INK = '#13213C'
r = pd.read_csv(f'{sys.argv[1]}/synoptic_judged_features.csv')
G = [('局地前線ではない', ['局地前線ではない'], '#6A7686', 'X'), ('局地前線', ['局地前線だけ', '総観規模の前線の影響を受けた局地前線'], '#B8451A', 'o'), ('総観規模の前線', ['総観規模の前線'], '#2B5C8A', 's')]
fig, ax = plt.subplots(1, 2, figsize=(17, 7), constrained_layout=True)
for n, l, c, m in G: q = r[r.label.isin(l) & r.v_kat.notna()]; ax[0].scatter(q.sp_3, q.v_kat, s=190, color=c, marker=m, edgecolor='white', lw=1.6, label=f'{n}({len(q)}事例)')
ax[0].axhline(0, color='#C5CBD5', lw=1.2, zorder=0); ax[0].set_xlabel('上空の風速(m/s)'); ax[0].set_ylabel('勝浦の上空の南風(m/s、負は北風)'); ax[0].legend(fontsize=17, loc='upper left', frameon=False); ax[0].set_title('① 確認した事例', fontsize=23, color=INK); ax[0].set_ylim(-14, 36); ax[0].set_yticks(range(-10, 31, 10))
ax[0].axhline(1.5, color=INK, ls='--', lw=1.8)
b = np.arange(-13.5, 30.1, 1.5); s = r.v_kat.dropna(); ax[1].hist(s[s < 1.5], b, color='#6A7686', edgecolor='white'); ax[1].hist(s[s >= 1.5], b, color='#B8451A', edgecolor='white'); ax[1].axvline(1.5, color=INK, ls='--', lw=1.8)
t = ax[1].get_ylim()[1]; ax[1].set_ylim(0, t * 1.15); ax[1].text(.8, t * 1.06, f'南風なし {(s < 1.5).sum()}事例', ha='right', color='#4A5566'); ax[1].text(2.2, t * 1.06, f'南風あり {(s >= 1.5).sum()}事例', color='#B8451A'); ax[1].set_xlabel('勝浦の上空の南風(m/s、負は北風)'); ax[1].set_ylabel('事例数'); ax[1].set_title(f'② 観測のある{len(s)}事例の分布', fontsize=23, color=INK)
for x in ax: x.spines[['top', 'right']].set_visible(False)
fig.savefig(sys.argv[2], dpi=110, facecolor='white')
