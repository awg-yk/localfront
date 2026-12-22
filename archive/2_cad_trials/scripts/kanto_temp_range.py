"""関東で一番気温が高い地点と一番低い地点の差(毎時)が、CAD の沿岸前線や局地前線の検出に使えるかを調べる。

【量】 60地点(標高200 m以下)の最高 − 最低。気温は 5 ℃/km で海面に直す。参考に、上位10%の地点と下位10%の地点の差、藤部 (1990) の測線の隣どうしの差の最大。
【比べる相手】 各 CAD を 7・14・21 日ずらした同じ時刻・同じ長さの期間(CAD と重なるものは除く)。226事例も同じように比べる。
【見分ける力】 期間の中央値が、相手より大きい確率(0.5 = 見分けられない、1.0 = 完全に見分けられる)。
出力: <data>/temp_range.md
使い方: python3 kanto_temp_range.py <hourly.pkl> <stations.csv> <data>
"""
import sys, pickle
import numpy as np, pandas as pd

A = pickle.load(open(sys.argv[1], 'rb')); S = pd.read_csv(sys.argv[2]).replace({'地点名': {'つくば': 'つくば（館野）'}}).set_index('地点名'); D = sys.argv[3]
IDX = pd.date_range('2009-11-01 01:00', '2025-04-01 00:00', freq='h'); WIN = IDX.month.isin([11, 12, 1, 2, 3]); HR = IDX.hour
names = [n for n in S.index if n in A]
T = pd.DataFrame({n: A[n].temp.reindex(IDX) + S.loc[n, '標高(m)'] * 0.005 for n in names}).where(pd.Series(WIN, index=IDX), axis=0)
ok = T.notna().sum(axis=1) >= 40; T = T[ok].reindex(IDX)
LN = ['銚子', '香取', '我孫子', 'さいたま', '寄居']
Q = {'最高 − 最低': T.max(axis=1) - T.min(axis=1), '上位10% − 下位10%': T.quantile(.9, axis=1) - T.quantile(.1, axis=1),
     '藤部の測線(隣どうしの差の最大)': pd.concat([T[a] - T[b] for a, b in zip(LN[:-1], LN[1:])], axis=1).max(axis=1)}
C = pd.read_csv(f'{D}/cad_ohara_events.csv', parse_dates=['start', 'end']); B = pd.read_csv(f'{D}/nm_events_base.csv', parse_dates=['start', 'end'])


def flag(E):
    s = pd.Series(False, index=IDX)
    for r in E.itertuples(): s[r.start:r.end] = True
    return s


def ctrl(E, f):
    out = []
    for r in E.itertuples():
        for d in (-21, -14, -7, 7, 14, 21):
            a, b = r.start + pd.Timedelta(days=d), r.end + pd.Timedelta(days=d)
            if a >= IDX[0] and b <= IDX[-1] and {a.month, b.month} <= {11, 12, 1, 2, 3} and not f[a:b].any(): out.append((a, b))
    return out


fC, fB = flag(C), flag(B); GOOD = [1023, 1028, 1039, 1079, 1084]
L = ['# 関東の最高気温と最低気温の差', '', f'{len(names)}地点、16冬の11〜3月、毎時、海面に直した気温。', '', '| 量 | 事例 | 期間の中央値(℃) | 相手の中央値(℃) | 見分ける力 |', '|---|---|---|---|---|']
for q, s in Q.items():
    for lab, E, f in (('CAD(85)', C, fC), ('局地前線(226)', B, fB)):
        a = np.array([s[r.start:r.end].median() for r in E.itertuples()]); b = np.array([s[x:y].median() for x, y in ctrl(E, f)])
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        auc = np.mean([(x > b).mean() + (x == b).mean() / 2 for x in a]); L.append(f'| {q} | {lab} | {np.median(a):.1f} | {np.median(b):.1f} | {auc:.2f} |')
r = Q['最高 − 最低']; no = WIN & ~fC.values & ~fB.values
night, day = (HR >= 18) | (HR < 7), (HR >= 10) & (HR < 16)
L += ['', '最高 − 最低 の時間帯別の平均(℃)', '', '| | 夜(18〜6時) | 昼(10〜15時) |', '|---|---|---|']
for lab, m in (('CAD', fC.values), ('局地前線', fB.values), ('どちらでもない', no)): L.append(f'| {lab} | {r[m & night].mean():.1f} | {r[m & day].mean():.1f} |')
hi, lo = T.dropna(how='all').idxmax(axis=1).reindex(IDX), T.dropna(how='all').idxmin(axis=1).reindex(IDX)
top = lambda s, m: '、'.join(f'{k} {v * 100:.0f}%' for k, v in s[m].value_counts(normalize=True).head(4).items())
L += ['', '一番高い地点・低い地点', '']
for lab, m in (('CAD', fC.values), ('局地前線', fB.values), ('どちらでもない・夜', no & night)): L.append(f'- {lab}: 高い {top(hi, m)} / 低い {top(lo, m)}')
L += ['', 'よい5事例(最高 − 最低の中央値、℃): ' + '、'.join(f'{n} {r[C.start[n - 1001]:C.end[n - 1001]].median():.1f}' for n in GOOD)]
open(f'{D}/temp_range.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
