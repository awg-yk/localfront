"""解析に使う事例(kanto_event_select.py の259事例)が、どこに・何月に・何時に多いか。

【場所】 0.05°セルごとに、期間中に一度でも前線の線(上位20%・50 km以上・風の差2 m/s以上、房総だけの線は除く)が通った事例の数。
【月・時刻】 事例の開始の月と時刻。4〜10月(2010〜2025年の16年)は、同じ条件で検出した events_other.csv(kanto_profile_other.py)。総観規模の前線は外していない。
出力: <data>/event_freq.md、event_freq_cells.csv、
      <figures>/2_frequency/events_map.png(地図)、events_month_hour.png(月・時刻)
使い方: python3 kanto_event_freq.py <data> <figures> <viewer> <標高タイルのフォルダ>
"""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import kanto_grid as K
from kanto_dem import load_dem
from kanto_profile_events import front_lines
plt.rcParams['font.family'] = 'IPAGothic'
D, Fg, VW, DEM = sys.argv[1:5]; NY, NX = len(K.LAT), len(K.LON)


SP = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end']); N = len(SP); t, off, cells, sel = front_lines(D); M = np.zeros((N, NY * NX), np.int16)
for i, (s, e) in enumerate(zip(SP.start, SP.end)):
    for q in sel[(t >= s.value) & (t <= e.value)]: M[i, cells[off[q]:off[q + 1]]] = 1
c = M.sum(0); la, lo = np.repeat(K.LAT, NX), np.tile(K.LON, NY); on = c > 0
pd.DataFrame(dict(lat=la, lon=lo, n=c))[on].round(2).to_csv(f'{D}/event_freq_cells.csv', index=False); south = la <= 35.8 + 1e-6; b = c.argmax()
OK = pd.read_csv(f'{D}/events_other.csv', parse_dates=['start', 'end'])
MO = SP.start.dt.month.value_counts().add(OK.start.dt.month.value_counts(), fill_value=0).reindex(range(1, 13), fill_value=0).astype(int); h3 = lambda x: np.bincount(x.start.dt.hour // 3, minlength=8)
dur = ((SP.end - SP.start) / pd.Timedelta('1h')).astype(int) + 1; hw, ho = h3(SP), h3(OK); old = pd.read_csv(f'{D}/../../archive/5_top5pct_180events/data/event_freq_cells.csv').set_index(['lat', 'lon']).n; q = pd.Series(c, index=pd.MultiIndex.from_arrays([la.round(2), lo.round(2)])); j = pd.concat([q, old], axis=1).fillna(0); j = j[(j > 0).any(axis=1)]
md = [f'# 事例の場所・月・時刻({N}事例)', '',
      f'- 1冬あたり {N / 16:.1f} 事例、継続時間の中央値 {dur.median():.0f} 時間',
      f'- 一番多い格子: {la[b]:.2f}°N {lo[b]:.2f}°E、{c[b]} 事例',
      f'- 北緯35.8°以南の割合: {c[south].sum() / c.sum() * 100:.0f}%',
      f'- 以前の180事例(上位5%)の地図との相関: {np.corrcoef(j.values.T)[0, 1]:.3f}', '',
      '## 月(1年あたり。4〜10月も同じ条件。天気図での確認はしていない)', '',
      '| 月 | ' + ' | '.join(map(str, MO.index)) + ' |', '|---' * 13 + '|',
      '| 事例数(16年) | ' + ' | '.join(map(str, MO)) + ' |', '| 1年あたり | ' + ' | '.join(f'{x / 16:.1f}' for x in MO) + ' |', '',
      f'4〜10月は {len(OK)} 事例(1年あたり {len(OK) / 16:.1f})。11〜3月の {N} 事例は、総観規模の前線と判定した12事例を外した数で、2014-01-10〜03-27 は上空の観測がなく対象外。', '',
      '## 開始時刻(3時間ごと、%)', '', '| | ' + ' | '.join(f'{3 * i}〜{3 * i + 3}時' for i in range(8)) + ' |', '|---' * 9 + '|']
for l, x in ((f'11〜3月({N})', hw), (f'4〜10月({len(OK)})', ho)): md.append(f'| {l} | ' + ' | '.join(f'{q / x.sum() * 100:.0f}' for q in x) + ' |')
open(f'{D}/event_freq.md', 'w').write('\n'.join(md) + '\n'); print('\n'.join(md))

E, sea, px, py = load_dem(VW, DEM); C = c.reshape(NY, NX)
fig, a = plt.subplots(figsize=(7.4, 7.6), layout='constrained'); a.imshow(sea.astype(float), cmap=ListedColormap(['#F6F4EE', '#D3E4F2']), extent=(0, E.shape[1], E.shape[0], 0), interpolation='nearest'); a.contour(np.where(sea, -1, np.nan_to_num(E, nan=0)), levels=[200], colors='#A69468', linewidths=.8); cm, nr = plt.get_cmap('YlOrRd'), plt.Normalize(0, C.max())
for i, j in zip(*np.nonzero(C >= 5)):
    xa, xb, ya, yb = px(K.LON[j] - .025), px(K.LON[j] + .025), py(K.LAT[i] + .025), py(K.LAT[i] - .025); a.add_patch(plt.Rectangle((xa, ya), xb - xa, yb - ya, color=cm(nr(C[i, j])), alpha=.85, lw=0))
a.contour(sea.astype(float), levels=[.5], colors='#14213D', linewidths=1.1)
a.set_xlim(px(138.95), px(140.95)); a.set_ylim(min(py(34.85), E.shape[0]), py(36.8)); a.axhline(py(35.8), color='#14213D', lw=1, ls=':'); a.set_xticks([]); a.set_yticks([])
cb = fig.colorbar(plt.cm.ScalarMappable(nr, cm), ax=a, shrink=.8, pad=.01); cb.set_label('事例数(格子ごと、5事例以上)', fontsize=17); cb.ax.tick_params(labelsize=15)
fig.savefig(f'{Fg}/2_frequency/events_map.png', dpi=150, facecolor='white'); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), layout='constrained')
ax[0].bar(range(1, 13), MO / 16, color=['#2F5D8A' if m in (11, 12, 1, 2, 3) else '#A3ADBA' for m in range(1, 13)], width=.75); ax[0].set_xticks(range(1, 13), [f'{m}月' for m in range(1, 13)]); ax[0].set_title('1年あたりの事例数(青 = 11〜3月、灰 = 4〜10月)', fontsize=13)
for i, x in enumerate(MO / 16): ax[0].text(i + 1, x + .04, f'{x:.1f}', ha='center', fontsize=10)
ax[1].bar(np.arange(8) - .2, hw / hw.sum() * 100, .38, color='#2F5D8A', label=f'11〜3月({N}事例)'); ax[1].bar(np.arange(8) + .2, ho / ho.sum() * 100, .38, color='#A3ADBA', label=f'4〜10月({len(OK)}事例)')
ax[1].set_xticks(range(8), [f'{3 * i}〜{3 * i + 3}時' for i in range(8)]); ax[1].set_title('開始時刻の割合 (%)', fontsize=13); ax[1].legend(frameon=False)
for x in ax: x.spines[['top', 'right']].set_visible(False)
fig.savefig(f'{Fg}/2_frequency/events_month_hour.png', dpi=110, facecolor='white')
