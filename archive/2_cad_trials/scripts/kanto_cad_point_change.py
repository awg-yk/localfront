"""1地点ごとの気温の時間変化で、CAD(Ohara and Yamazaki 2024 の方法の85事例)の沿岸前線を検出できるかを調べる。

【気温の変化】 地点の気温の「全地点の平均からの差」が、1時間または3時間でしきい値以上変わる(日変化を除くため差をとる。藤部 1992 の条件 (e) と同じ考え方)。
【比べる相手】 各 CAD 事例を前後 7・14・21 日ずらした、同じ時刻・同じ長さの期間(CAD の期間と重なるものは除く)。
  CAD で多く、ずらした期間で少なければ、検出に使える。
【境目の強さ】 同じ期間に、動かない前線でも残る量として、海岸の地点と内陸の地点の気温差(銚子・鹿嶋・横芝光の最高 − 成田・佐倉・我孫子の平均)も比べる。
出力: <data>/cad_point_change.md
使い方: python3 kanto_cad_point_change.py <hourly.pkl> <stations.csv> <data>
"""
import sys, pickle
import numpy as np, pandas as pd

A = pickle.load(open(sys.argv[1], 'rb')); D = sys.argv[3]
st = pd.read_csv(sys.argv[2]).replace({'地点名': {'つくば': 'つくば（館野）'}}); st = st[st['標高(m)'] < 150]; names = [n for n in st['地点名'] if n in A]
IDX = pd.date_range('2009-11-01 01:00', '2025-04-01 00:00', freq='h')
T = pd.DataFrame({n: A[n].temp.reindex(IDX) for n in names}); T[~IDX.isin(IDX[IDX.month.isin([11, 12, 1, 2, 3])])] = np.nan
dep = T.sub(T.mean(axis=1), axis=0)
C = pd.read_csv(f'{D}/cad_ohara_events.csv', parse_dates=['start', 'end'])
cad = pd.Series(False, index=IDX)
for r in C.itertuples(): cad[r.start:r.end] = True
ctl = []
for r in C.itertuples():
    for d in (-21, -14, -7, 7, 14, 21):
        a, b = r.start + pd.Timedelta(days=d), r.end + pd.Timedelta(days=d)
        if a < IDX[0] or b > IDX[-1] or not {a.month, b.month} <= {11, 12, 1, 2, 3} or cad[a:b].any(): continue
        ctl.append((a, b))
ev = [(r.start, r.end) for r in C.itertuples()]
P = pd.read_csv(f'{D}/fujibe_passages.csv', parse_dates=['t'])
GOOD = [1023, 1028, 1039, 1079, 1084]
L = ['# 1地点ごとの気温の時間変化で CAD の沿岸前線を検出できるか', '', f'CAD {len(ev)}事例、比べる相手(7・14・21日ずらした同じ時刻)の期間 {len(ctl)}。地点は標高150 m未満の{len(names)}地点。', '',
     '| 見る量 | CAD: 地点数の中央値 | 相手: 中央値 | CAD: 8地点以上 | 相手: 8地点以上 | ' + ' | '.join(map(str, GOOD)) + ' |', '|---' * (5 + len(GOOD)) + '|']


def row(lab, fn):
    a = np.array([fn(*x) for x in ev]); b = np.array([fn(*x) for x in ctl])
    L.append(f'| {lab} | {np.median(a):.0f} | {np.median(b):.0f} | {(a >= 8).mean() * 100:.0f}% | {(b >= 8).mean() * 100:.0f}% | ' + ' | '.join(str(a[n - 1001]) for n in GOOD) + ' |')


row('藤部 (1992) の条件(気温・風・風向)', lambda a, b: P[(P.t >= a) & (P.t <= b)].station.nunique())
for h, thr in ((1, 1.5), (1, 2.0), (3, 3.0)):
    d = (dep - dep.shift(h)).abs() >= thr
    row(f'気温だけ: {h}時間で {thr} ℃ 以上', lambda a, b: int(d[a:b].any().sum()))
gap = T[['銚子', '鹿嶋', '横芝光']].max(axis=1) - T[['成田', '佐倉', '我孫子']].mean(axis=1)
g = lambda a, b: float(gap[a:b].median())
a = np.array([g(*x) for x in ev]); b = np.array([g(*x) for x in ctl])
L += ['', '動かない前線でも残る量(海岸の最高気温 − 内陸の平均、期間の中央値、℃)',
      f'- CAD: 中央値 {np.nanmedian(a):.1f}、3 ℃ 以上 {np.nanmean(a >= 3) * 100:.0f}%。相手: 中央値 {np.nanmedian(b):.1f}、3 ℃ 以上 {np.nanmean(b >= 3) * 100:.0f}%',
      '- よい5事例: ' + '、'.join(f'{n} {a[n - 1001]:.1f}' for n in GOOD)]
hr = pd.Series(IDX.hour, index=IDX)
dn = lambda W, night: np.nanmean(np.concatenate([gap[x:y][(hr[x:y] >= 18) | (hr[x:y] < 7)] if night else gap[x:y][(hr[x:y] >= 10) & (hr[x:y] < 16)] for x, y in W]))
L += [f'- 夜(18〜6時)の平均: CAD {dn(ev, True):.1f}、相手 {dn(ctl, True):.1f}。昼(10〜15時)の平均: CAD {dn(ev, False):.1f}、相手 {dn(ctl, False):.1f}']
open(f'{D}/cad_point_change.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
print(T.loc['2014-02-08 03:00':'2014-02-08 20:00', ['銚子', '鹿嶋', '横芝光', '香取', '成田', '佐倉']].T.to_string())
