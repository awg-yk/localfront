"""格子法の前線検出(16冬)の統計: 冬ごとの事例数、月別の事例数、時刻別の前線の出現率、前線ラインの緯度の分布、事例の継続時間。
使い方: python3 kanto_grid_stats.py <out/data> <out/figures>
"""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

D, F = sys.argv[1], sys.argv[2]
H = pd.read_csv(f'{D}/grid_front_hourly_all.csv', parse_dates=['t'], index_col='t')
E = pd.read_csv(f'{D}/grid_front_events_all.csv', parse_dates=['start', 'end', 'peak'])
nw = E.winter.nunique() if len(E) else 16
nw = 16
L = [f'# 格子法の前線(2009/10〜2024/25、16冬、12〜2月)', '',
     f'- 事例数: {len(E)}(1冬あたり {len(E)/nw:.1f})、前線ありの時間: {int(H.front.sum())}/{len(H)}({H.front.mean()*100:.1f}%)',
     f'- 継続時間: 中央値 {E.hours.median():.0f} 時間、四分位 {E.hours.quantile(.25):.0f}〜{E.hours.quantile(.75):.0f} 時間、最長 {E.hours.max()} 時間', '']
pw = E.groupby('winter').size().reindex([f'{y}/{(y+1)%100:02d}' for y in range(2009, 2025)], fill_value=0)
pm = E.groupby(E.peak.dt.month).size().reindex([12, 1, 2], fill_value=0) / nw
hh = H.groupby(H.index.hour).front.mean() * 100
lat = H.loc[H.front, 'lat']
L += ['## 冬ごとの事例数', '', ' '.join(f'{k}:{v}' for k, v in pw.items()), '',
      '## 月別(最盛期の月、1冬あたり)', '', ' '.join(f'{m}月:{v:.1f}' for m, v in pm.items()), '',
      '## 時刻別の前線ありの割合(%)', '', ' '.join(f'{h}時:{v:.1f}' for h, v in hh.items()), '',
      '## 前線ラインの平均緯度(前線ありの時刻)', '',
      f'中央値 {lat.median():.2f}°N、10%値 {lat.quantile(.1):.2f}、90%値 {lat.quantile(.9):.2f}', '']
open(f'{D}/grid_front_stats.md', 'w').write('\n'.join(L)); print('\n'.join(L))

fig, ax = plt.subplots(2, 2, figsize=(12, 8))
ax[0, 0].bar(range(len(pw)), pw.values, color='#555'); ax[0, 0].set_xticks(range(len(pw))); ax[0, 0].set_xticklabels(pw.index, rotation=60, fontsize=7)
ax[0, 0].set_title('Events per winter (Dec-Feb)'); ax[0, 0].set_ylabel('events')
for i, v in enumerate(pw.values): ax[0, 0].text(i, v, str(v), ha='center', va='bottom', fontsize=7)
ax[0, 1].bar(['Dec', 'Jan', 'Feb'], pm.values, color='#555'); ax[0, 1].set_title('Events per winter by month (month of peak)'); ax[0, 1].set_ylabel('events / winter')
for i, v in enumerate(pm.values): ax[0, 1].text(i, v, f'{v:.1f}', ha='center', va='bottom', fontsize=8)
ax[1, 0].bar(hh.index, hh.values, color='#555'); ax[1, 0].set_xticks(range(0, 24, 3)); ax[1, 0].set_xlabel('hour (JST)'); ax[1, 0].set_ylabel('% of hours with a front')
ax[1, 0].set_title('Frequency of fronts by hour')
ax[1, 1].hist(lat, bins=np.arange(34.9, 37.25, 0.1), color='#555'); ax[1, 1].set_xlabel('mean latitude of the front line (N)'); ax[1, 1].set_ylabel('hours')
ax[1, 1].set_title('Position of the front (hours with a front)')
fig.suptitle('Grid-based local fronts, winters 2009/10-2024/25 (|grad T| top 5%, length >= 50 km, wind diff >= 2 m/s)', fontsize=10)
fig.tight_layout(); fig.savefig(f'{F}/2_frequency/grid_front_stats.png', dpi=90)
