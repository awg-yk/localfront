"""10分値と時別値で、局地前線の移動速度を比べる(2023/24冬)。

時間の細かさ以外は同じにするため、10分値(毎正時の値は時別値と完全に一致)から、時別値と同じ格子法で10分ごとに前線の位置を求める。
【事例】 基本の条件(海からの風 5 m/s・前線形成関数の線・50 km以上・6時間以上)の2023/24冬の事例。事例の始まりから終わりまで。
【前線の位置】 kanto_speed.py の hour_state と同じ(条件を満たす前線ラインを延ばした線、2 kmおきの点)。しきい値は上位20%。
【速さ】 kanto_speed.py の step_speed と同じ(後の時刻の各点から、前の時刻の線の最も近い点までの、前線に直角な移動の中央値)。
        冷たい側へ進むと正。
  - 1時間の速さ v60: 正時 → 次の正時(時別値と同じ)
  - 30分の速さ v30: 30分前 → その時刻 を2倍(km/h)
  - 10分の速さ v10: 10分前 → その時刻 を6倍(km/h)
  比べること: (1) 1時間の速さと、その1時間の中の10分の速さの平均  (2) 1時間では止まって見える(|v60| < 3 km/h)のに、
  その中の30分の速さが |v30| >= 5 km/h になる時間(隠れた速い動き) (3) 速さの分布。
【地点の通過時刻からの速さ】 kanto_airport_arrival.py の通過(airport_passages.csv)を使い、はっきりした通過ごとに、
        40 km以内の地点(同じ事例・同じ向き・前後3時間以内、自分を含め5地点以上)の通過時刻に平面を当てはめて速さを出す。
        同じ地点の組で、10分値の通過時刻と時別値の通過時刻(距離を直線でつないで0になる時刻)の両方で求めて比べる。
出力: <data>/speed_10min.csv(10分ごと)、speed_10min_hourly.csv(1時間ごと)、speed_10min_summary.md、<figures>/speed_10min.png
使い方: python3 kanto_speed_10min.py <tenmin.pkl> <stations.csv> <data> <figures>
"""
import sys, pickle
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import kanto_grid as K
import kanto_speed as KS
from kanto_common import load_stations

R_LOCAL, NMIN_FIT = 40.0, 5
T = pickle.load(open(sys.argv[1], 'rb')); T['つくば（館野）'] = T.pop('つくば')
S = load_stations(sys.argv[2]); D, Fg = sys.argv[3], sys.argv[4]
names = [n for n in S if n in T]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
KS.A, KS.names, KS.xy, KS.mask, KS.THR = T, names, xy, mask, KS.threshold(D)
XY = dict(zip(names, xy))
E = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end']).set_index('event')
E = E[(E.start >= '2023-11-01') & (E.start < '2024-04-01')].reset_index(drop=True)


def sp(a, b, f):
    if not (a and b): return np.nan
    v, _ = KS.step_speed(a, b); return v * f


rows = []
for e, r in E.iterrows():
    ts = pd.date_range(r.start - pd.Timedelta('1h'), r.end, freq='10min')
    st = {t: KS.hour_state(t) for t in ts}
    for t in ts[6:]:
        g = lambda m: st.get(t - pd.Timedelta(minutes=m))
        rows.append(dict(event=e, t=t, v10=sp(g(10), st[t], 6), v30=sp(g(30), st[t], 2), v60=sp(g(60), st[t], 1) if t.minute == 0 else np.nan,
                         lat=st[t]['lat'] if st[t] else np.nan))
    print(f'{e + 1}/{len(E)}', flush=True)
V = pd.DataFrame(rows); V.to_csv(f'{D}/speed_10min.csv', index=False)

# 1時間ごとにまとめる(t は1時間の終わりの正時)
Hh = []
for (e, t), x in V[V.t.dt.minute == 0].set_index(['event', 't']).iterrows():
    w = V[(V.event == e) & (V.t > t - pd.Timedelta('60min')) & (V.t <= t)]
    w30 = w[w.t.dt.minute.isin([0, 30])]
    Hh.append(dict(event=e, t=t, v60=x.v60, v10_mean=w.v10.mean() if w.v10.notna().sum() == 6 else np.nan,
                   v30_absmax=w.v30.abs().max(), v30_a=w30.v30.values[0] if len(w30) == 2 else np.nan,
                   v30_b=w30.v30.values[1] if len(w30) == 2 else np.nan))
Hh = pd.DataFrame(Hh); Hh.to_csv(f'{D}/speed_10min_hourly.csv', index=False)

# 地点の通過時刻からの速さ
P = pd.read_csv(f'{D}/airport_passages.csv', parse_dates=['h', 't_hourly', 't_10min']); P = P[P.clear & P.t_10min.notna()]
F = []
for _, p in P.iterrows():
    X0 = XY[p.station]
    q = P[(P.event == p.event) & (P.warm == p.warm)].copy()
    q['d'] = [np.hypot(*(XY[n] - X0)) for n in q.station]
    q = q[(q.d <= R_LOCAL) & ((q.t_10min - p.t_10min).abs() <= pd.Timedelta(hours=3))].sort_values('d').drop_duplicates('station')
    if len(q) < NMIN_FIT: continue
    Xm = np.c_[np.ones(len(q)), np.array([XY[n] for n in q.station]) - X0]
    out = dict(station=p.station, event=p.event, warm=p.warm, n=len(q))
    for key in ('t_10min', 't_hourly'):
        tt = (q[key] - p[key]).dt.total_seconds().values / 3600
        c, *_ = np.linalg.lstsq(Xm, tt, rcond=None); gr = np.hypot(c[1], c[2])
        out['v_' + key[2:]] = 1 / gr if gr > 0 else np.nan
        out['rms_' + key[2:]] = float(np.sqrt(np.mean((Xm @ c - tt) ** 2)) * 60)
    F.append(out)
F = pd.DataFrame(F)

# まとめ
h = Hh.dropna(subset=['v60', 'v10_mean'])
d = (h.v10_mean - h.v60)
L = ['# 10分値と時別値の移動速度の比較(2023/24冬、' + str(len(E)) + '事例)', '',
     '同じ格子法で、10分ごとに前線の位置を求めた(毎正時の値は時別値と同じ)。速さは前線全体の中央値(前線に直角、冷たい側へ進むと正)。', '',
     f'## 1時間の速さと、その中の10分の速さの平均({len(h)} 時間)', '',
     f'- 差(10分の平均 − 1時間)の中央値 {d.median():+.2f} km/h、絶対値の中央値 {d.abs().median():.2f} km/h、相関 {np.corrcoef(h.v60, h.v10_mean)[0, 1]:.2f}',
     f'- |1時間の速さ| の中央値 {h.v60.abs().median():.1f} km/h、|10分の速さの平均| の中央値 {h.v10_mean.abs().median():.1f} km/h', '']
st_ = Hh[Hh.v60.abs() < 3]
L += ['## 1時間では止まって見える時間の中の速い動き', '',
      f'- |1時間の速さ| < 3 km/h の {len(st_)} 時間のうち、その中の30分の速さが |v| >= 5 km/h になる時間 {(st_.v30_absmax >= 5).sum()} '
      f'({(st_.v30_absmax >= 5).mean() * 100:.0f}%)、>= 10 km/h {(st_.v30_absmax >= 10).sum()} ({(st_.v30_absmax >= 10).mean() * 100:.0f}%)(30分の区切りを10分ずつずらした最大)']
hh = st_.dropna(subset=['v30_a', 'v30_b']); bb = hh[(hh.v30_a.abs() >= 5) | (hh.v30_b.abs() >= 5)]
L += [f'- 正時〜30分と30分〜正時の2つに分けると、どちらかが |v| >= 5 km/h の時間は {len(bb)} / {len(hh)}。そのうち2つの向きが逆(行って戻る)は '
      f'{(np.sign(bb.v30_a) != np.sign(bb.v30_b)).mean() * 100:.0f}%(止まって見える時間全体では {(np.sign(hh.v30_a) != np.sign(hh.v30_b)).mean() * 100:.0f}%)。'
      '速い動きの多くは、行って戻る揺れ(または位置のぶれ)で、1時間では見えない前進や後退ではない。', '']
v10 = V.v10.dropna(); v30 = V.v30.dropna(); v60 = V.v60.dropna()
L += ['## 速さの分布(|v|、km/h)', '', '| | 件数 | 25% | 50% | 75% | 90% | 止まっている(< 2 km/h)の割合 |', '|---|---|---|---|---|---|---|']
for lab, x in (('1時間', v60), ('30分', v30), ('10分', v10)):
    q_ = np.percentile(x.abs(), [25, 50, 75, 90])
    L.append(f'| {lab} | {len(x)} | ' + ' | '.join(f'{v:.1f}' for v in q_) + f' | {(x.abs() < 2).mean() * 100:.0f}% |')
L += ['', '(10分の速さは、10分間の位置のぶれ(1〜2 km)を6倍するので、止まっていても数 km/h の値が出やすい。)', '']
if len(F):
    g = F.dropna(subset=['v_10min', 'v_hourly'])
    L += [f'## 地点の通過時刻からの速さ(40 km以内の5地点以上、{len(g)} 回)', '',
          f'- 10分値の通過時刻から {g.v_10min.median():.1f} km/h、時別値の通過時刻から {g.v_hourly.median():.1f} km/h(中央値)。'
          f'比(時別値 / 10分値)の中央値 {(g.v_hourly / g.v_10min).median():.2f}、相関 {np.corrcoef(np.log(g.v_10min), np.log(g.v_hourly))[0, 1]:.2f}(対数)',
          f'- 平面の当てはまり(通過時刻のずれの二乗平均): 10分値 {g.rms_10min.median():.0f} 分、時別値 {g.rms_hourly.median():.0f} 分(中央値)', '']
open(f'{D}/speed_10min_summary.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))

# 図
fig, ax = plt.subplots(1, 4, figsize=(19, 4.6))
ex = E.index[(E.start <= '2023-12-16') & (E.end >= '2023-12-16')]   # 図(a)の例: 2023-12-16 0時を含む事例
if len(ex):
    x = V[V.event == ex[0]]
    ax[0].plot(x.t, x.v10, color='#c9cdd3', lw=1, label='10-min')
    ax[0].plot(x.t[x.t.dt.minute % 30 == 0], x.v30[x.t.dt.minute % 30 == 0], color='#8fbdf0', lw=1.5, marker='o', ms=3, label='30-min')
    y = x[x.t.dt.minute == 0]; ax[0].step(y.t, y.v60, where='pre', color='#257de0', lw=2, label='1-hour')
    ax[0].axhline(0, color='#191919', lw=.8); ax[0].set_ylim(-25, 25); ax[0].legend(fontsize=8, frameon=False)
    ax[0].set_title(f'(a) Front speed, {E.start[ex[0]]:%Y-%m-%d %H:%M} to {E.end[ex[0]]:%m-%d %H:%M} JST', fontsize=10); ax[0].set_ylabel('km/h (+ = toward cold side)')
    ax[0].tick_params(axis='x', labelsize=8, rotation=30)
ax[1].scatter(h.v60, h.v10_mean, s=14, color='#257de0', alpha=.7, edgecolor='none'); lim = [-20, 20]
ax[1].plot(lim, lim, color='#666666', lw=1, ls='--'); ax[1].set_xlim(lim); ax[1].set_ylim(lim)
ax[1].set_xlabel('1-hour speed (km/h)'); ax[1].set_ylabel('mean of 10-min speeds in that hour (km/h)'); ax[1].set_title(f'(b) Hourly vs 10-min (n={len(h)} hours)', fontsize=10)
b = np.arange(0, 31, 1)
for lab, x_, col in (('1-hour', v60, '#257de0'), ('30-min', v30, '#8fbdf0')):
    ax[2].hist(x_.abs().clip(upper=30), bins=b, density=True, histtype='step', lw=2, color=col, label=lab)
ax[2].set_xlabel('|speed| (km/h)'); ax[2].set_ylabel('density'); ax[2].legend(fontsize=8, frameon=False); ax[2].set_title('(c) Distribution of speed', fontsize=10)
if len(F):
    ax[3].scatter(g.v_10min, g.v_hourly, s=16, color='#f47230', alpha=.8, edgecolor='none')
    ax[3].set_xscale('log'); ax[3].set_yscale('log'); lim = [1, 200]; ax[3].plot(lim, lim, color='#666666', lw=1, ls='--')
    ax[3].set_xlim(lim); ax[3].set_ylim(lim); ax[3].set_xlabel('speed from 10-min passage times (km/h)'); ax[3].set_ylabel('speed from hourly passage times (km/h)')
    ax[3].set_title(f'(d) Local speed from station passages (n={len(g)})', fontsize=10)
for a_ in ax: a_.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig(f'{Fg}/3_speed/speed_10min.png', dpi=100)
