"""明瞭な前線の移動速度のまとめと、停滞した前線・移動した前線の条件の比較(kanto_speed.py の出力から)。

【1時間ごとの速度】 kanto_speed.py の値(前線に直角、冷たい側へ進むと正)を、前後1時間を含む3時間の移動平均にする。
        観測点の間隔(約20 km)のため、前線の位置は1時間ごとにはとびとびに動く。3時間でならして、その影響を小さくする。
【事例の動きの大きさ】 = ならした速度の絶対値の平均(km/h)。
        正味の速度(符号付きの平均)は使わない。夜に北へ進み朝に南へ戻る前線では、行きと帰りが打ち消し合って0に近くなり、
        よく動いた前線を「停滞」と誤って分けてしまうため(例: 2023-12-15〜16)。
【停滞と移動】 動きの大きさで事例を3等分し、小さい1/3を「停滞」、大きい1/3を「移動」とする(しきい値を決めずに分ける)。
【時刻ごとの動き】 ならした速度を、日本時の時刻ごとに集める(しきい値なし)。進む(正)・戻る(負)が何時に多いかを見る。
【比べる量】 kanto_speed.py の docstring を参照。内陸の冷え込みは、北緯36°以北の地点の平均気温の、事例開始の6時間前から開始までの変化。
        検定は事例を単位にする(同じ事例の時刻どうしは独立でないため)。
使い方: python3 kanto_speed_summary.py <hourly.pkl> <stations.csv> <data> <figures> [all]
  all をつけると、外す前の226事例(speed_*_all.csv)について speed_events_all.csv だけを作る(総観規模の前線の確認用)。
"""
import sys, pickle
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from kanto_common import load_stations
import os
K_THR = int(os.environ.get("SPEED_K", 1))   # kanto_speed.py と同じ(題の表記だけに使う)

A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); D, Fg = sys.argv[3], sys.argv[4]; SX = '_all' if sys.argv[5:] == ['all'] else ''
inland = [n for n in S if n in A and S[n][0] >= 36.0]
Tin = pd.DataFrame({n: A[n].temp for n in inland}).mean(1)
H = pd.read_csv(f'{D}/speed_hourly{SX}.csv', parse_dates=['t']); SP = pd.read_csv(f'{D}/speed_spans{SX}.csv', parse_dates=['start', 'end'])
sp = H[H.speed.notna()][['event', 't', 'speed', 'ns_speed']].sort_values(['event', 't'])
sp['v3'] = sp.groupby('event').speed.transform(lambda x: x.rolling(3, center=True, min_periods=2).mean())
st = H[H.get('state') == True]

E = []
for r in SP.itertuples():
    x = sp[sp.event == r.event]; y = st[st.event == r.event]
    E.append(dict(event=r.event, start=r.start, end=r.end, dur=int((r.end - r.start) / pd.Timedelta('1h')) + 1,
                  month=r.start.month, start_hour=r.start.hour, n_speed=len(x),
                  activity=x.v3.abs().mean(), net_speed=x.speed.mean(), max_adv=x.v3.max(), max_ret=x.v3.min(),
                  lat_range=y.lat.max() - y.lat.min(), mean_lat=y.lat.mean(),
                  dT=y.dT.mean(), G=y.G.mean(), Vw=y.Vw.mean(), Vc=y.Vc.mean(), Voshima=y.Voshima.mean(),
                  v_katsuura=y.v_katsuura.mean(), depth_kumagaya=y.depth_kumagaya.median(),
                  inland_cooling=Tin.get(r.start, np.nan) - Tin.get(r.start - pd.Timedelta('6h'), np.nan)))
Ev = pd.DataFrame(E); Ev = Ev[Ev.n_speed >= 3].copy()
q = Ev.activity.quantile([1 / 3, 2 / 3]).values
Ev['class'] = np.where(Ev.activity <= q[0], 'stationary', np.where(Ev.activity >= q[1], 'moving', 'middle'))
Ev.assign(start=Ev.start.dt.strftime('%Y-%m-%d %H'), end=Ev.end.dt.strftime('%Y-%m-%d %H')).round(3).to_csv(f'{D}/speed_events{SX}.csv', index=False)
if SX: sys.exit()
sp['hour'] = sp.t.dt.hour
hod = sp.groupby('hour').v3.agg(['median', lambda x: x.quantile(.25), lambda x: x.quantile(.75), 'size']); hod.columns = ['med', 'q25', 'q75', 'n']

FAC = [('dT', '前線の両側の気温差 (℃、30 km)'), ('inland_cooling', '内陸の冷え込み(開始前6時間の気温変化、℃)'),
       ('Voshima', '大島の南風成分 (m/s)'), ('Vw', '暖かい側の南風成分 (m/s)'), ('Vc', '冷たい側の南風成分 (m/s)'),
       ('G', '前線の温度傾度 (℃/100 km)'), ('dur', '継続時間 (h)'), ('v_katsuura', '勝浦 1000 m以下の南風成分 (m/s、2020年以降)'),
       ('depth_kumagaya', '熊谷の冷たい空気の層の厚さ (m、2020年以降)')]
s_, m_ = Ev[Ev['class'] == 'stationary'], Ev[Ev['class'] == 'moving']
L = ['# 明瞭な前線の移動速度と停滞の条件(11〜3月、2009/10〜2024/25)', '',
     f'事例: 上位{[10, 5, 3][K_THR]}%の温度傾度・50 km以上・風の差2 m/s以上・6時間以上の226事例から46事例を外した(kanto_event_select.py) {len(SP)} 事例。速度が3時間以上求まった {len(Ev)} 事例、{len(sp)} 時間。',
     '速度は前線に直角、正 = 冷たい側へ進む(暖かい空気が押し込む)、負 = 暖かい側へ戻る。3時間の移動平均。', '',
     '## 速度の分布', '',
     f'- 1時間ごと(3時間平均): 中央値 {sp.v3.median():+.1f} km/h、絶対値の中央値 {sp.v3.abs().median():.1f} km/h、'
     f'10〜90% {sp.v3.quantile(.1):+.1f}〜{sp.v3.quantile(.9):+.1f} km/h、絶対値5 km/h以上 {(sp.v3.abs() >= 5).mean() * 100:.0f}%',
     f'- 事例の動きの大きさ(速度の絶対値の平均): 中央値 {Ev.activity.median():.1f} km/h、10〜90% {Ev.activity.quantile(.1):.1f}〜{Ev.activity.quantile(.9):.1f} km/h',
     f'- 事例の最大の前進(3時間平均): 中央値 {Ev.max_adv.median():+.1f} km/h / 最大の後退: 中央値 {Ev.max_ret.median():+.1f} km/h',
     f'- 停滞 = 動きの大きさが下1/3({q[0]:.1f} km/h 以下)、{len(s_)} 事例 / 移動 = 上1/3({q[1]:.1f} km/h 以上)、{len(m_)} 事例', '',
     '## 時刻ごとの速度(日本時、3時間平均、中央値 [25〜75%])', '',
     '| 時刻 | ' + ' | '.join(f'{h}' for h in hod.index) + ' |', '|---' * (len(hod) + 1) + '|',
     '| 中央値 | ' + ' | '.join(f'{v:+.1f}' for v in hod.med) + ' |', '| 時間数 | ' + ' | '.join(f'{int(v)}' for v in hod.n) + ' |', '',
     '## 停滞と移動の比較(事例単位、中央値、マン・ホイットニーの検定)と、動きの大きさとの順位相関', '',
     '| 量 | 停滞 | 移動 | p値 | 事例数(停滞/移動) | 動きの大きさとの相関 |', '|---|---|---|---|---|---|']
for c, lab in FAC:
    a_, b_ = s_[c].dropna(), m_[c].dropna(); z = Ev[[c, 'activity']].dropna()
    p = stats.mannwhitneyu(a_, b_).pvalue if min(len(a_), len(b_)) >= 3 else np.nan
    r = stats.spearmanr(z[c], z.activity)[0] if len(z) >= 5 else np.nan
    L.append(f'| {lab} | {a_.median():.2f} | {b_.median():.2f} | {p:.3f} | {len(a_)}/{len(b_)} | {r:+.2f} |')
L += ['', '## 停滞・移動の事例の月・開始時刻(6時間ごと)', '', '```', pd.crosstab(Ev['class'], Ev.month).to_string(), '',
      pd.crosstab(Ev['class'], Ev.start_hour // 6 * 6).to_string(), '```']
open(f'{D}/speed_summary.md', 'w').write('\n'.join(L)); print('\n'.join(L))

fig, axs = plt.subplots(2, 5, figsize=(22, 9))
ax = axs[0, 0]; ax.hist(sp.v3.clip(-30, 30), bins=np.arange(-30, 31, 2), color='gray')
ax.set_xlabel('speed normal to front, 3-h mean (km/h, + toward cold side)'); ax.set_title(f'Hourly speeds (n={len(sp)})')
ax = axs[0, 1]; ax.fill_between(hod.index, hod.q25, hod.q75, color='gray', alpha=.3); ax.plot(hod.index, hod.med, 'k-o', ms=3)
ax.axhline(0, color='k', lw=.6); ax.set_xticks(range(0, 24, 3)); ax.set_xlabel('hour (JST)'); ax.set_ylabel('km/h')
ax.set_title('Speed by hour (median, 25-75%)'); ax.grid(alpha=.3)
ax = axs[0, 2]; ax.hist(Ev.activity.clip(0, 15), bins=np.arange(0, 15.5, .5), color='gray')
for v in q: ax.axvline(v, color='r', ls=':')
ax.set_xlabel('event mean |speed| (km/h)'); ax.set_title(f'Event activity (n={len(Ev)}); red: terciles')
TT = {'dT': 'Temp. difference across front (C, 30 km)', 'inland_cooling': 'Inland cooling, 6 h before start (C)',
      'Voshima': 'Oshima surface S-wind (m/s)', 'Vw': 'Warm-side S-wind (m/s)', 'Vc': 'Cold-side S-wind (m/s)',
      'v_katsuura': 'Katsuura S-wind <=1000 m (m/s, 2020-)', 'depth_kumagaya': 'Kumagaya cold-layer depth (m, 2020-)'}
for ax, c in zip(list(axs[0, 3:]) + list(axs[1]), TT):
    data = [Ev[Ev['class'] == k][c].dropna() for k in ('stationary', 'middle', 'moving')]
    ax.boxplot(data, tick_labels=[f'stationary\n(n={len(data[0])})', f'middle\n(n={len(data[1])})', f'moving\n(n={len(data[2])})'])
    ax.set_title(TT[c], fontsize=10); ax.grid(alpha=.3)
fig.suptitle(f'Speed of distinct fronts (top {[10, 5, 3][K_THR]}% gradient, >=50 km, wind diff >=2 m/s, >=6 h), Nov-Mar 2009/10-2024/25, {len(Ev)} events', fontsize=11)
fig.tight_layout(); fig.savefig(f'{Fg}/3_speed/speed_conditions.png', dpi=80); plt.close(fig)
