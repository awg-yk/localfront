"""空港(羽田・成田)の風向急変のうち、明瞭な前線の事例の期間中に起きた割合(11〜3月、2009/10〜2024/25 冬)。

急変の判定は以前の 3_explorer/scripts/make_explorer_data.py の A(風向急変)と同じ: 前の30分と後の30分の風向をベクトル平均し、
差が90°以上、後の3点すべてが前の平均風向から90°以上離れ、後の平均風速が5 m/s 以上(変化にかかる時間10分以内)。60分以内の候補は1回にまとめる。
事例の期間: <data>/speed_spans.csv(明瞭な前線、上位5%・50 km・風の差2 m/s・6時間以上、226事例)。急変の時刻を正時に切り捨てて照らし合わせる。
比べる基準: 事例の期間が11〜3月の全時間に占める割合。
使い方: python3 kanto_airport_share.py <リポジトリの根>   出力: 2_kanto_front/data/airport_share.md
"""
import sys
import numpy as np, pandas as pd

ROOT = sys.argv[1]; D = f'{ROOT}/2_kanto_front/data'


def angdiff(a, b):
    return np.abs((a - b + 180) % 360 - 180)


def detect(df, diff=90, ws_min=5.0, gap=0, m=3, nb=3, merge=6):
    th = np.deg2rad(df.wdir.values); x, y = np.cos(th), np.sin(th)
    s = pd.DataFrame({'x': x, 'y': y, 'ws': df.ws.values}, index=df.index)
    rb = s.rolling(nb, min_periods=nb).mean(); ra = s.rolling(m, min_periods=m).mean()
    bd = (np.rad2deg(np.arctan2(rb.y.shift(gap + 1), rb.x.shift(gap + 1))) % 360)
    ad = (np.rad2deg(np.arctan2(ra.y.shift(-(m - 1)), ra.x.shift(-(m - 1)))) % 360)
    cond = angdiff(ad, bd) >= diff
    for j in range(m):
        cond &= angdiff(df.wdir.shift(-j), bd) >= diff
    cond &= ra.ws.shift(-(m - 1)) >= ws_min
    cand = np.flatnonzero(cond.fillna(False).values); starts = []; last = -10 ** 9
    for i in cand:
        if i - last > max(merge, gap + m): starts.append(i)
        last = i
    return df.index[starts]


IDX = pd.date_range('2009-11-01 01:00', '2025-04-01 00:00', freq='h'); IDX = IDX[IDX.month.isin([11, 12, 1, 2, 3])]
SP = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end'])
front = pd.Series(False, index=IDX)
for r in SP.itertuples(): front[r.start:r.end] = True
share = front.mean() * 100
L = ['# 空港の風向急変と明瞭な前線の事例の期間(11〜3月、2009/10〜2024/25 冬)', '',
     f'事例: {len(SP)}(speed_spans.csv)。事例の期間は11〜3月の全時間の {share:.2f}%。', '',
     '| 地点 | 11〜3月の急変 | 事例の期間中 | 割合 | 偶然との比 |', '|---|---|---|---|---|']
for stn, jp in (('haneda', '羽田'), ('narita', '成田')):
    df = pd.read_pickle(f'{ROOT}/1_haneda_narita/data/{stn}_clean.pkl').asfreq('10min')
    t = detect(df).floor('h'); t = t[(t >= IDX[0]) & (t <= IDX[-1]) & t.month.isin([11, 12, 1, 2, 3])]
    inn = front.reindex(t).fillna(False)
    L.append(f'| {jp} | {len(t)} | {int(inn.sum())} | {inn.mean() * 100:.1f}% | {inn.mean() * 100 / share:.1f} |')
open(f'{D}/airport_share.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
