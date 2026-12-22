"""解析に使う事例(kanto_event_select.py で外した後の180事例)が、どこに・何月に・何時に多いか。

【場所】 0.05°セルごとに、期間中に一度でも前線の線(上位5%・50 km以上・風の差2 m/s以上)が通った事例の数。
【月・時刻】 事例の開始の月と時刻。4〜10月(2010〜2025年の16年、nm_events_other.csv の6時間以上の事例)にも、同じ勝浦の上空の南風の条件(1.5 m/s 以上、観測なしは残す)を当てはめて比べる。
  4〜10月は天気図での確認をしていないので、総観規模の前線を外していない。
出力: <data>/event_freq.md、event_freq_cells.csv、nm_events_other_wp.csv(4〜10月の6時間以上の事例と勝浦の南風)、
      <figures>/2_frequency/events_map.png(地図。海の上の格子は薄い色、黒点 = 観測点)、events_month_hour.png(月・時刻)
使い方: python3 kanto_event_freq.py <data> <figures> <viewer> <標高タイルのフォルダ>
"""
import sys
from multiprocessing import Pool
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import kanto_grid as K
from kanto_dem import load_dem
V_MIN = 1.5      # kanto_event_select.py と同じ
plt.rcParams['font.family'] = 'IPAGothic'
D, Fg, VW, DEM = sys.argv[1:5]; NY, NX = len(K.LAT), len(K.LON)


def wp(y):
    w = pd.read_csv(f'{D}/windprofiler/wp_{y}.csv.gz', parse_dates=['time'], usecols=['time', 'station', 'height_m', 'v'])
    w = w[(w.station == 'katsuura') & w.height_m.between(300, 1100)]; return w.assign(h=w.time.dt.round('h')).groupby('h').v.mean()


SA = pd.read_csv(f'{D}/speed_spans_all.csv', parse_dates=['start', 'end']); SP = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end']); keep = SA.event.isin(SP.event).values; N = len(SP)
z = dict(np.load(f'{D}/nm_runs.npz')); off = np.r_[0, np.cumsum(z['ncell'])]
sel = np.flatnonzero((z['k'] == 1) & (z['len'] >= 50) & ((z['dv'] >= K.WIND_MIN) | (z['de'] >= K.WIND_MIN))); t = z['t'][sel]
M = np.zeros((len(SA), NY * NX), np.int16)
for i, (s, e) in enumerate(zip(SA.start, SA.end)):
    for q in sel[(t >= s.value) & (t <= e.value)]: M[i, z['cells'][off[q]:off[q + 1]]] = 1
cA, c = M.sum(0), M[keep].sum(0); la, lo = np.repeat(K.LAT, NX), np.tile(K.LON, NY); on = cA > 0
pd.DataFrame(dict(lat=la, lon=lo, n=c, n_all=cA))[on].round(2).to_csv(f'{D}/event_freq_cells.csv', index=False)
south = la <= 35.8 + 1e-6; b = c.argmax()

O = pd.read_csv(f'{D}/nm_events_other.csv'); O = O[O.dur >= 6].copy()
for k in ('start', 'end'): O[k] = pd.to_datetime(O[k], format='%Y-%m-%d %H')
with Pool(4) as p: v = pd.concat(p.map(wp, sorted(set(O.start.dt.year)), chunksize=1)).groupby(level=0).mean()
O['v_katsuura'] = [v.reindex(pd.date_range(a, b_, freq='h')).median() for a, b_ in zip(O.start, O.end)]
O['keep'] = ~(O.v_katsuura < V_MIN); O.round(2).to_csv(f'{D}/nm_events_other_wp.csv', index=False); OK = O[O.keep]
MO = SP.start.dt.month.value_counts().add(OK.start.dt.month.value_counts(), fill_value=0).reindex(range(1, 13), fill_value=0).astype(int)
MA_ = SA.start.dt.month.value_counts().add(O.start.dt.month.value_counts(), fill_value=0).reindex(range(1, 13), fill_value=0).astype(int)
h3 = lambda x: np.bincount(x.start.dt.hour // 3, minlength=8)
dur = ((SP.end - SP.start) / pd.Timedelta('1h')).astype(int) + 1
hw, ho, ha = h3(SP), h3(OK), h3(SA)
md = [f'# 事例の場所・月・時刻({N}事例。外す前 {len(SA)}事例)', '',
      f'- 1冬あたり {N / 16:.1f} 事例、継続時間の中央値 {dur.median():.0f} 時間',
      f'- 一番多い格子: {la[b]:.2f}°N {lo[b]:.2f}°E、{c[b]} 事例(外す前の一番多い格子: {la[cA.argmax()]:.2f}°N {lo[cA.argmax()]:.2f}°E、{cA.max()} 事例)',
      f'- 北緯35.8°以南の割合: {c[south].sum() / c.sum() * 100:.0f}%(外す前 {cA[south].sum() / cA.sum() * 100:.0f}%)',
      f'- 外す前の地図との相関: {np.corrcoef(c[on], cA[on])[0, 1]:.3f}', '',
      '## 月(1年あたり。4〜10月は同じ上空の南風の条件だけを当てはめ、天気図での確認はしていない)', '',
      '| 月 | ' + ' | '.join(map(str, MO.index)) + ' |', '|---' * 13 + '|',
      '| 事例数(16年) | ' + ' | '.join(map(str, MO)) + ' |', '| 1年あたり | ' + ' | '.join(f'{x / 16:.1f}' for x in MO) + ' |', '| 外す前(16年) | ' + ' | '.join(map(str, MA_)) + ' |', '',
      f'4〜10月: {len(O)} 事例のうち {len(OK)} 事例が残る(勝浦の観測なし {int(O.v_katsuura.isna().sum())})。', '',
      '## 開始時刻(3時間ごと、%)', '', '| | ' + ' | '.join(f'{3 * i}〜{3 * i + 3}時' for i in range(8)) + ' |', '|---' * 9 + '|']
for l, x in ((f'11〜3月({N})', hw), (f'11〜3月 外す前({len(SA)})', ha), (f'4〜10月({len(OK)})', ho)): md.append(f'| {l} | ' + ' | '.join(f'{q / x.sum() * 100:.0f}' for q in x) + ' |')
open(f'{D}/event_freq.md', 'w').write('\n'.join(md) + '\n'); print('\n'.join(md))

E, sea, px, py = load_dem(VW, DEM); C = c.reshape(NY, NX)
fig, a = plt.subplots(figsize=(7.4, 7.6), layout='constrained'); a.imshow(sea.astype(float), cmap=ListedColormap(['#F6F4EE', '#D3E4F2']), extent=(0, E.shape[1], E.shape[0], 0), interpolation='nearest'); a.contour(np.where(sea, -1, np.nan_to_num(E, nan=0)), levels=[200], colors='#A69468', linewidths=.8); cm, nr = plt.get_cmap('YlOrRd'), plt.Normalize(0, C.max())
for i, j in zip(*np.nonzero(C >= 5)):
    xa, xb, ya, yb = px(K.LON[j] - .025), px(K.LON[j] + .025), py(K.LAT[i] + .025), py(K.LAT[i] - .025); a.add_patch(plt.Rectangle((xa, ya), xb - xa, yb - ya, color=cm(nr(C[i, j])), alpha=.3 if sea[int(py(K.LAT[i])), int(px(K.LON[j]))] else .85, lw=0))   # 海の上は観測点がなく位置が不確かなので薄くする
a.contour(sea.astype(float), levels=[.5], colors='#14213D', linewidths=1.1)
st = pd.read_csv(f'{D}/kanto_amedas_stations_alt200.csv'); a.scatter(px(st['経度'].values), py(st['緯度'].values), s=13, color='#14213D', edgecolor='white', lw=.6, zorder=5)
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
