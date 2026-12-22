"""移動速度の回数分布(1 km/h ごと)。
(a) 前線の線の動きから出す速さ(方法1): 明瞭な前線180事例(16冬、11〜3月)の1時間ごとの速さ(speed_hourly.csv)。
    冷たい側へ進む(暖かい空気が押し込む)を正、暖かい側へ戻る(冷たい空気が押し返す)を負とする。±30 km/h を超える値は両端の棒に入れる。
(b) 地点を通った時刻から出す速さ(方法2): 2023/24冬、40 km以内5地点以上の10分値の通過時刻に平面を当てはめた速さ
    (kanto_speed_10min.py と同じ計算)。向きは持たない(大きさだけ)。60 km/h を超える値は右端の棒に入れる。
出力: <figures>/speed_hist.png、<data>/speed_hist.csv(1 km/h ごとの回数)
使い方: python3 kanto_speed_hist.py <data> <figures> <stations.csv>
"""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import kanto_grid as K
from kanto_common import load_stations

D, Fg = sys.argv[1], sys.argv[2]
H = pd.read_csv(f'{D}/speed_hourly.csv'); v = H.speed.dropna().values

# 方法2(kanto_speed_10min.py と同じ平面の当てはめ)
S = load_stations(sys.argv[3]); names = list(S); XY = dict(zip(names, K.station_xy(S, names)))
P = pd.read_csv(f'{D}/airport_passages.csv', parse_dates=['t_10min']); P = P[P.clear & P.t_10min.notna()]
w = []
for _, p in P.iterrows():
    X0 = XY[p.station]; q = P[(P.event == p.event) & (P.warm == p.warm)].copy()
    q['d'] = [np.hypot(*(XY[n] - X0)) for n in q.station]
    q = q[(q.d <= 40) & ((q.t_10min - p.t_10min).abs() <= pd.Timedelta(hours=3))].sort_values('d').drop_duplicates('station')
    if len(q) < 5: continue
    M = np.c_[np.ones(len(q)), np.array([XY[n] for n in q.station]) - X0]
    c, *_ = np.linalg.lstsq(M, (q.t_10min - p.t_10min).dt.total_seconds().values / 3600, rcond=None)
    g = np.hypot(c[1], c[2]); w.append(1 / g if g > 0 else np.nan)
w = np.array([x for x in w if np.isfinite(x)])

ea = np.arange(-30, 31, 1); va = np.clip(v, -29.999, 29.999); ca = np.histogram(va, bins=ea)[0]
eb = np.arange(0, 61, 1); cb = np.histogram(np.clip(w, 0, 59.999), bins=eb)[0]
pd.DataFrame({'bin_from': ea[:-1], 'bin_to': ea[1:], 'count': ca}).assign(method='1_line_hourly').pipe(
    lambda a: pd.concat([a, pd.DataFrame({'bin_from': eb[:-1], 'bin_to': eb[1:], 'count': cb, 'method': '2_passage_10min'})])
).to_csv(f'{D}/speed_hist.csv', index=False)

fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw=dict(width_ratios=[1.35, 1]))
cols = np.where(ea[:-1] >= 0, '#f47230', '#257de0')
ax[0].bar(ea[:-1] + .5, ca, width=1, color=cols, edgecolor='white', linewidth=1)
ax[0].axvline(0, color='#191919', lw=1)
ax[0].set_xlim(-30, 30); ax[0].set_xticks(np.arange(-30, 31, 5))
ax[0].set_xlabel('front speed (km/h)   negative: cold air pushes back  |  positive: warm air pushes in')
ax[0].set_ylabel('hours')
st = (np.abs(v) < 2).mean() * 100
ax[0].set_title(f'(a) Method 1: hourly movement of the front line, 180 clear events, 16 winters (n={len(v)} hours)\n'
                f'median |v| {np.median(np.abs(v)):.1f} km/h, |v| < 2 km/h: {st:.0f}%, beyond +-30 km/h put in end bars', fontsize=10)
ax[1].bar(eb[:-1] + .5, cb, width=1, color='#8a8f98', edgecolor='white', linewidth=1)
ax[1].set_xlim(0, 60); ax[1].set_xticks(np.arange(0, 61, 5))
ax[1].set_xlabel('front speed (km/h)'); ax[1].set_ylabel('passages')
ax[1].set_title(f'(b) Method 2: from 10-min passage times at nearby stations, 2023/24 (n={len(w)})\n'
                f'median {np.median(w):.1f} km/h, over 60 km/h put in last bar', fontsize=10)
for a_ in ax: a_.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig(f'{Fg}/3_speed/speed_hist.png', dpi=110)
print(len(v), np.median(np.abs(v)), st, (v > 0).mean(), len(w), np.median(w))
print('peak bins a:', sorted(zip(ca, ea[:-1]))[-5:])
print('a |v|>=10 share', (np.abs(v) >= 10).mean(), ' b <5', (w < 5).mean(), '5-20', ((w>=5)&(w<20)).mean(), '>=30', (w>=30).mean())
