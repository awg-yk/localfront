"""3_explorer/page/data.json を、ページ(ダッシュボード)が読む表(CSV)に分ける。
使い方: python3 make_explorer_csv.py <リポジトリの根>   出力: 3_explorer/page/csv/*.csv
  b_summary: B の条件ごとの事例数など   b_month / b_hour / b_dur: 月別・開始時刻別(1冬あたり)、継続時間の分布
  b_map: 0.05°セルごとの事例数(0のセルは省く)
"""
import sys, json, csv
ROOT = sys.argv[1]; D = json.load(open(f'{ROOT}/3_explorer/page/data.json')); O = f'{ROOT}/3_explorer/page/csv'
def w(name, head, rows):
    with open(f'{O}/{name}.csv', 'w', newline='') as f:
        c = csv.writer(f); c.writerow(head); c.writerows(rows)
B = D['B']; ax = B['axes'] if isinstance(B['axes'], list) else None
s, mo, hr, du, mp = [], [], [], [], []
for key, c in B['combos'].items():
    k, L, dv, dur = key.split('_')
    s.append([key, ['10%', '5%', '3%'][int(k)], L, dv, dur, c['n'], c['per'], c['dur_med'], c['time_frac']])
    mo += [[key, m, v] for m, v in zip([11, 12, 1, 2, 3], c['month'])]
    hr += [[key, h, v] for h, v in enumerate(c['hour'])]
    du += [[key, b, v] for b, v in zip(['3-6', '7-9', '10-12', '13-18', '19+'], c['dur'])]
    mp += [[key, la, lo, v] for (la, lo), v in zip(B['cells'], c['map']) if v]
w('b_summary', ['key', 'pct', 'len_km', 'dv', 'min_h', 'events', 'per_winter', 'dur_median_h', 'time_share_pct'], s)
w('b_month', ['key', 'month', 'per_winter'], mo); w('b_hour', ['key', 'hour', 'per_winter'], hr)
w('b_dur', ['key', 'dur_h', 'events'], du); w('b_map', ['key', 'lat', 'lon', 'events'], mp)
