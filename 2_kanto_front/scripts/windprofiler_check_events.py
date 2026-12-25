"""採用した事例(speed_spans.csv)の時刻に、上空にも前線の縦の構造(windprofiler_criterion.py の判定A)があったかを、事例でない時刻と比べる。
地上の風の並び(勝浦が南風、熊谷か水戸が北風、どちらも 1 m/s 以上)がそろった時刻だけで比べるので、差は上空の風から生じる。
検出には、熊谷の上空の風を「総観規模の前線の形を外す」ためだけに使っている(勝浦・水戸の上空は使っていない)。
使い方: python3 windprofiler_check_events.py <data>   出力: <data>/wp_check_events.md"""
import sys
import pandas as pd
D = sys.argv[1]; P = pd.read_csv(f'{D}/wp_front_structure_hourly.csv', parse_dates=['time'], index_col='time'); P = P[P.index.month.isin([11, 12, 1, 2, 3]) & (P.index >= '2009-11-01') & (P.index < '2025-04-02')]
S = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end']); x = pd.Series(False, index=P.index)
for r in S.itertuples(): x[r.start:r.end] = True
ok = P.PF.notna() & (P.katsuura_Vs_sfc >= 1) & ((P.kumagaya_Vs_sfc <= -1) | (P.mito_Vs_sfc <= -1)); L = [f'# 上空の前線の構造({len(S)}事例)', '', '| 期間 | 事例の時刻 | 構造あり | 事例でない時刻 | 構造あり |', '|---|---|---|---|---|']
for n, a, b in (('16冬', '2009', '2026'), ('2009/10〜2018/19', '2009', '2019-07'), ('2019/20〜2024/25', '2019-07', '2026')):
    m = ok & (P.index >= a) & (P.index < b); L.append(f'| {n} | {(m & x).sum()} | {P.PF[m & x].mean() * 100:.0f}% | {(m & ~x).sum()} | {P.PF[m & ~x].mean() * 100:.0f}% |')
open(f'{D}/wp_check_events.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
