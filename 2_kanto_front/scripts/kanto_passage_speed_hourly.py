"""地点を通った時刻から出す前線の速さ(方法2)を、時別値で16冬分求める。

【事例】 局地前線300事例(kanto_speed.py と同じ。speed_spans.csv)。各事例の3時間前から3時間後まで。
【前線の位置】 kanto_speed.py と同じ(前線形成関数が1 ℃/100 km/時以上の範囲の前線ライン)。
【地点を通った時刻】 1時間ごとに地点と前線の距離 s(前線に直角、暖かい側が正)を測り、
        となり合う正時で符号が変わったら、その1時間に通ったとする。通った時刻 = s を直線でつないで0になる時刻。
        その1時間の地点の気温が、向きどおりに1.0 ℃以上変わったもの(暖かい空気が来たら上昇、冷たい空気なら下降)だけを使う。
        (2023/24冬の10分値の通過時刻とのずれは、絶対値の中央値18分。b96880c:archive/7_10min/)
【速さ】 ある地点を通ったとき、40 km以内で同じ事例・同じ向きに前後3時間以内に通った地点(自分を含め5地点以上)の
        通った時刻に平面を当てはめ、傾きの逆数を速さ(km/h)とする。10分値の通過時刻から出した速さとの比は0.92、相関0.88(b96880c:archive/7_10min/)。
出力: <data>/passages_hourly.csv(すべての通過)、<data>/passage_speed_hourly.csv(速さが出せた通過)、<figures>/passage_speed_hist.png
使い方: python3 kanto_passage_speed_hourly.py <hourly.pkl> <stations.csv> <data> <figures>
"""
import sys, pickle, math
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import kanto_grid as K
import kanto_speed as KS
from kanto_common import load_stations

PAD, DT_MIN, R_LOCAL, NMIN = 3, 1.0, 40.0, 5
SMAX, ALONG = 60.0, 10.0   # 前線からの距離と、線に沿ったずれの上限(km)


def dist_signed(st, X):
    """前線の位置 st(hour_state の結果)と地点 X(km)から、前線に直角な距離 s(暖かい側が正)。使えないときは NaN。"""
    if st is None: return np.nan
    ok = np.isfinite(st['n']).all(1)
    if not ok.any(): return np.nan
    P, n = st['P'][ok], st['n'][ok]
    d = np.hypot(*(P - X).T); j = int(np.argmin(d))
    s = float(((X - P[j]) * n[j]).sum()); along = math.sqrt(max(d[j] ** 2 - s ** 2, 0))
    return s if (along < ALONG and abs(s) <= SMAX) else np.nan


A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); D, Fg = sys.argv[3], sys.argv[4]
names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
KS.A, KS.names, KS.xy, KS.mask, KS.THR = A, names, xy, mask, KS.threshold(D)
XY = dict(zip(names, xy))
E = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end'])

P = []
for _, r in E.iterrows():
    hrs = pd.date_range(r.start - pd.Timedelta(hours=PAD), r.end + pd.Timedelta(hours=PAD), freq='h')
    st = {t: KS.hour_state(t) for t in hrs}
    for n in names:
        v = np.array([dist_signed(st[t], XY[n]) for t in hrs]); T = A[n].temp.reindex(hrs).values
        for i in range(len(hrs) - 1):
            if not (np.isfinite(v[i]) and np.isfinite(v[i + 1]) and v[i] * v[i + 1] < 0): continue
            warm = v[i] < 0 < v[i + 1]; dT = T[i + 1] - T[i]
            if not np.isfinite(dT) or (dT if warm else -dT) < DT_MIN: continue
            P.append(dict(event=r.event, station=n, warm=warm, t=hrs[i] + pd.Timedelta(hours=v[i] / (v[i] - v[i + 1])), dT=dT))
    if r.event % 20 == 0: print(r.event, flush=True)
P = pd.DataFrame(P); P.to_csv(f'{D}/passages_hourly.csv', index=False)
out = []
for _, p in P.iterrows():
    X0 = XY[p.station]; q = P[(P.event == p.event) & (P.warm == p.warm)].copy()
    q['d'] = [np.hypot(*(XY[n] - X0)) for n in q.station]
    q = q[(q.d <= R_LOCAL) & ((q.t - p.t).abs() <= pd.Timedelta(hours=3))].sort_values('d').drop_duplicates('station')
    if len(q) < NMIN: continue
    M = np.c_[np.ones(len(q)), np.array([XY[n] for n in q.station]) - X0]
    c, *_ = np.linalg.lstsq(M, (q.t - p.t).dt.total_seconds().values / 3600, rcond=None); g = np.hypot(c[1], c[2])
    out.append(dict(event=p.event, station=p.station, warm=p.warm, t=p.t, n=len(q), speed=1 / g if g > 0 else np.nan,
                    rms_min=float(np.sqrt(np.mean((M @ c - (q.t - p.t).dt.total_seconds().values / 3600) ** 2)) * 60)))
O = pd.DataFrame(out).dropna(subset=['speed']); O.to_csv(f'{D}/passage_speed_hourly.csv', index=False)

# 図: 1 km/h ごとの回数。暖かい空気が来た通過と冷たい空気が来た通過を積み上げる
edges = np.arange(0, 41, 1); x = O.speed.clip(upper=39.999)
cw = np.histogram(x[O.warm], bins=edges)[0]; cc = np.histogram(x[~O.warm], bins=edges)[0]
fig, ax = plt.subplots(figsize=(11, 4.8))
ax.bar(edges[:-1] + .5, cw, width=1, color='#f47230', edgecolor='white', linewidth=1, label=f'warm air arrives (n={int(O.warm.sum())})')
ax.bar(edges[:-1] + .5, cc, width=1, bottom=cw, color='#257de0', edgecolor='white', linewidth=1, label=f'cold air arrives (n={int((~O.warm).sum())})')
ax.axvline(O.speed.median(), color='#191919', lw=1, ls='--')
ax.text(O.speed.median() + .4, ax.get_ylim()[1] * .95, f'median {O.speed.median():.1f} km/h', fontsize=9, va='top')
ax.set_xlim(0, 40); ax.set_xticks(np.arange(0, 41, 5)); ax.set_xlabel('front speed when passing a station (km/h)   (last bar: 40 km/h or more)')
ax.set_ylabel('passages'); ax.legend(frameon=False, fontsize=9)
ax.set_title(f'Front speed from hourly passage times at nearby stations, 300 events, 16 winters (n={len(O)})', fontsize=10)
ax.spines[['top', 'right']].set_visible(False); fig.tight_layout(); fig.savefig(f'{Fg}/3_speed/passage_speed_hist.png', dpi=110)
s = O.speed
print(len(P), len(O), 'median', round(s.median(), 1), 'warm', round(s[O.warm].median(), 1), 'cold', round(s[~O.warm].median(), 1))
for a, b in [(0, 5), (5, 10), (10, 15), (15, 20), (20, 30), (30, 40), (40, 999)]:
    m = (s >= a) & (s < b); print(a, b, m.sum(), round(m.mean() * 100), int((m & O.warm).sum()), int((m & ~O.warm).sum()))
print('peak bins', sorted(zip(cw + cc, edges[:-1]))[-5:], 'rms median', round(O.rms_min.median()))
