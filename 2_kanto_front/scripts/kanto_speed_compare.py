"""方法1と方法2の速さの分布を、同じ横軸(速さの大きさ、1 km/h ごと、0〜40 km/h)と割合(%)で並べる。
どちらも明瞭な前線129事例(16冬、11〜3月、時別値)。
  上: 方法1 = 前線の線の1時間ごとの動き(speed_hourly.csv、向きを除いた大きさ |v|)。止まっている時間も含む。
  下: 方法2 = 地点を通った時刻から出す速さ(passage_speed_hourly.csv)。前線が地点を通り過ぎるときだけ。
40 km/h 以上は右端の棒に入れる。
使い方: python3 kanto_speed_compare.py <data> <figures>
"""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

D, Fg = sys.argv[1], sys.argv[2]
v1 = pd.read_csv(f'{D}/speed_hourly.csv').speed.dropna().abs()
v2 = pd.read_csv(f'{D}/passage_speed_hourly.csv').speed.dropna()
edges = np.arange(0, 41, 1)
fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True, sharey=True)
for a_, v, col, t in ((ax[0], v1, '#257de0', f'Method 1: hourly movement of the front line (all hours, n={len(v1)} hours)'),
                      (ax[1], v2, '#f47230', f'Method 2: speed when the front passes a station (n={len(v2)} passages)')):
    c = np.histogram(v.clip(upper=39.999), bins=edges)[0] / len(v) * 100
    a_.bar(edges[:-1] + .5, c, width=1, color=col, edgecolor='white', linewidth=1)
    m = v.median(); a_.axvline(m, color='#191919', lw=1, ls='--')
    a_.text(m + .4, 30, f'median {m:.1f} km/h', fontsize=9, va='top')
    a_.set_title(t, fontsize=10, loc='left'); a_.set_ylabel('% of cases'); a_.spines[['top', 'right']].set_visible(False)
ax[1].set_xlim(0, 40); ax[1].set_xticks(np.arange(0, 41, 5)); ax[0].set_ylim(0, 34)
ax[1].set_xlabel('front speed (km/h, size only)   (last bar: 40 km/h or more)')
fig.suptitle('Front speed in 129 clear events, 16 winters (Nov-Mar)', fontsize=11)
fig.tight_layout(); fig.savefig(f'{Fg}/3_speed/speed_compare.png', dpi=110)
for a, b in [(0, 2), (2, 5), (5, 10), (10, 15), (15, 20), (20, 40), (40, 999)]:
    print(a, b, round(((v1 >= a) & (v1 < b)).mean() * 100), round(((v2 >= a) & (v2 < b)).mean() * 100))
