"""八溝山地からの冷気流が、停滞の帯(とくに鹿島灘側)に関係しているかを時別値で調べる(259事例、3時間の区切り)。

【停滞の場所】 3時間の区切りを線全体の速度の中央値で分け(止まった「時刻」を選ぶため、地図の分け方 kanto_speed_cells.py(格子ごと・1時間)とは別)、停滞(|v| < 2 km/h)の区切りについて
  線の点が次の範囲に5点(約10 km)以上あり、もう一方には5点未満の区切りを、その側で止まったとする(両方に当たる区切りは除く)。
  鹿島灘側 = 北緯35.9〜36.6°・東経140.35°以東、東京湾側 = 北緯35.55〜35.8°・東経139.6〜140.2°。
【比べる相手】 11〜3月(2009/10〜2024/25冬)の全時刻のうち、停滞の区切りと同じ時刻(時)の分布になるように重みを付けたもの(ふだんの冬)。
【見るもの】 区切りの3時間(t−2〜t)の各時刻で
  - 風: 静穏(0 m/s)、北西〜北(292.5〜22.5°、八溝山地から吹き下ろす向き)、それ以外 の割合
  - 気温: 60地点の平均からの差(℃)。山地のふもと → 平野 → 海岸 の順に並べる
出力: <data>/yamizo_drainage.md、<figures>/yamizo_drainage.png
使い方: python3 kanto_yamizo_drainage.py <hourly.pkl> <stations.csv> <data> <figures>
"""
import sys, pickle
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from kanto_common import load_stations
HP, SP, D, Fg = sys.argv[1:5]
A = pickle.load(open(HP, 'rb')); S = load_stations(SP); names = [n for n in S if n in A]
ST = [('大子', 'foothill'), ('那須烏山', 'foothill'), ('常陸大宮', 'foothill'), ('笠間', 'foothill'),
      ('水戸', 'plain'), ('鉾田', 'plain'), ('日立', 'coast'), ('北茨城', 'coast')]
EN = {'大子': 'Daigo', '那須烏山': 'Nasukarasuyama', '常陸大宮': 'Hitachiomiya', '笠間': 'Kasama', '水戸': 'Mito', '鉾田': 'Hokota', '日立': 'Hitachi', '北茨城': 'Kitaibaraki'}
IDX = pd.date_range('2009-11-01 01:00', '2025-04-01 00:00', freq='h'); IDX = IDX[IDX.month.isin([11, 12, 1, 2, 3])]
T = pd.DataFrame({n: A[n].temp.reindex(IDX) for n in names}); dep = T.sub(T.mean(1), axis=0)

P = pd.read_csv(f'{D}/speed_points_w3.csv.gz', parse_dates=['t'])
P = P.join(P.groupby(['event', 't']).v.median().rename('vs'), on=['event', 't']); P = P[P.vs.abs() < 2]
ne = (P.lat >= 35.9) & (P.lat < 36.6) & (P.lon >= 140.35); bay = (P.lat >= 35.55) & (P.lat < 35.8) & (P.lon >= 139.6) & (P.lon < 140.2)
g = P.assign(is_ne=ne, is_bay=bay).groupby(['event', 't'])[['is_ne', 'is_bay']].sum()
grp = {'Kashima-nada side': g.index[(g.is_ne >= 5) & (g.is_bay < 5)], 'Tokyo Bay side': g.index[(g.is_bay >= 5) & (g.is_ne < 5)]}   # 片方だけで止まった区切り
def hours(ix):
    h = sorted({t - pd.Timedelta(hours=k) for _, t in ix for k in (0, 1, 2)}); return pd.DatetimeIndex([x for x in h if x in T.index])
H = {k: hours(v) for k, v in grp.items()}
H['all stalls'] = hours(g.index)
def wind_cat(n, hrs):
    ws, wd = A[n].ws.reindex(hrs), A[n].wd.reindex(hrs); ok = ws.notna()   # 静穏は風向が空欄
    calm = (ws == 0); nw = (ws > 0) & ((wd >= 292.5) | (wd <= 22.5))
    return calm[ok].mean() * 100, nw[ok].mean() * 100
def weights(hrs):
    """比べる相手: 停滞の時刻と同じ『時』の分布になるようにふだんの冬の全時刻に重み"""
    p = pd.Series(hrs.hour).value_counts(normalize=True); base = pd.Series(IDX.hour, index=IDX).map(pd.Series(IDX.hour).value_counts(normalize=True))
    return pd.Series(IDX.hour, index=IDX).map(p).fillna(0) / base
rows = []
for k, hrs in H.items():
    w = weights(hrs)
    for n, kind in ST:
        c, nw = wind_cat(n, hrs)
        ws, wd = A[n].ws.reindex(IDX), A[n].wd.reindex(IDX); ok = ws.notna()
        cr = np.average((ws == 0)[ok], weights=w[ok]) * 100; nr = np.average(((ws > 0) & ((wd >= 292.5) | (wd <= 22.5)))[ok], weights=w[ok]) * 100
        d = dep[n]; okd = d.notna()
        rows.append(dict(group=k, station=n, kind=kind, hours=len(hrs), calm=round(c), calm_ref=round(cr), nw=round(nw), nw_ref=round(nr),
                         dep=round(float(d.reindex(hrs).mean()), 2), dep_ref=round(float(np.average(d[okd], weights=w[okd])), 2)))
R = pd.DataFrame(rows)
GR = []
# ふもと − 平野、平野 − 海岸 の気温差(冷気流の強さと、前線をはさむ差の目安)
for k, hrs in H.items():
    w = weights(hrs)
    for nm, (p, q) in {'大子 − 水戸(ふもと − 平野)': ('大子', '水戸'), '常陸大宮 − 水戸': ('常陸大宮', '水戸'), '水戸 − 日立(平野 − 海岸)': ('水戸', '日立'), '大子 − 真岡(八溝のふもと − 八溝の西の内陸)': ('大子', '真岡'), '常陸大宮 − 真岡': ('常陸大宮', '真岡')}.items():
        d = (T[p] - T[q]); ok = d.notna()
        GR.append(dict(group=k, pair=nm, stall=round(float(d.reindex(hrs).mean()), 2), usual=round(float(np.average(d[ok], weights=w[ok])), 2)))
        print(k, nm, '停滞', round(float(d.reindex(hrs).mean()), 2), 'ふだん', round(float(np.average(d[ok], weights=w[ok])), 2))
L = ['# 八溝山地からの冷気流と停滞の帯(時別値、259事例)', '',
     f'停滞の区切りの時刻数: 鹿島灘側 {len(H["Kashima-nada side"])}、東京湾側 {len(H["Tokyo Bay side"])}、全体 {len(H["all stalls"])}。',
     'ref = ふだんの冬(11〜3月の全時刻を、停滞の時刻と同じ時の分布に重み付け)。', '']
for k in H:
    x = R[R.group == k]
    L += [f'## {k}', '', '| 地点 | 位置 | 静穏 % | (ふだん) | 北西〜北の風 % | (ふだん) | 平均からの気温差 ℃ | (ふだん) |', '|---|---|---|---|---|---|---|---|']
    L += [f'| {r.station} | {dict(foothill="ふもと", plain="平野", coast="海岸")[r.kind]} | {r.calm} | {r.calm_ref} | {r.nw} | {r.nw_ref} | {r.dep:+.2f} | {r.dep_ref:+.2f} |' for r in x.itertuples()] + ['']
G = pd.DataFrame(GR); L += ['## 2地点の気温差(℃)', '', '| 停滞した側 | 2地点 | 停滞 | ふだん | 差 |', '|---|---|---|---|---|']
L += [f'| {r.group} | {r.pair} | {r.stall:+.2f} | {r.usual:+.2f} | {r.stall - r.usual:+.2f} |' for r in G.itertuples()] + ['']
open(f'{D}/yamizo_drainage.md', 'w').write('\n'.join(L)); print('\n'.join(L))

fig, axs = plt.subplots(1, 2, figsize=(14, 5.2))
xs = np.arange(len(ST)); labs = [EN[n] for n, _ in ST]
for k, c, off in (('Kashima-nada side', '#d95f02', -0.2), ('Tokyo Bay side', '#1b9e77', 0.2)):
    x = R[R.group == k]
    axs[0].bar(xs + off, x.nw - x.nw_ref, 0.38, color=c, label=k)
    axs[1].bar(xs + off, x.dep - x.dep_ref, 0.38, color=c, label=k)
for a, t in zip(axs, ('NW-N wind (downslope from Yamizo): stalled minus usual (percentage points)', 'Temperature vs 59-station mean: stalled minus usual (deg C)')):
    a.axhline(0, color='k', lw=0.8); a.set_xticks(xs); a.set_xticklabels(labs, rotation=30, ha='right'); a.set_title(t, fontsize=10); a.legend(fontsize=9)
    a.axvspan(-0.5, 3.5, color='0.92', zorder=0); a.text(1.5, a.get_ylim()[1] * 0.92, 'foothills', ha='center', fontsize=9)
    a.text(4.5, a.get_ylim()[1] * 0.92, 'plain', ha='center', fontsize=9); a.text(6.5, a.get_ylim()[1] * 0.92, 'coast', ha='center', fontsize=9)
fig.suptitle('Yamizo foothills to Kashima-nada coast, during stalled fronts (hourly AMeDAS, hour-of-day matched reference)', fontsize=11)
fig.tight_layout(); fig.savefig(f'{Fg}/3_speed/yamizo_drainage.png', dpi=100)
