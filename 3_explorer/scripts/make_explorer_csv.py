"""3_explorer/page/data.json を、ページ(ダッシュボード)が読む表(CSV)に分ける。
使い方: python3 make_explorer_csv.py <リポジトリの根>   出力: 3_explorer/page/csv/*.csv
  b_summary: B の条件ごとの事例数など   b_month / b_hour / b_dur: 月別・開始時刻別(1冬あたり)、継続時間の分布
  b_map: 0.05°セルごとの事例数(0のセルは省く)
  a_summary: A の地点・条件ごとの事例数など   a_month / a_hour: 月別・時刻別(1年あたり)
  a_trans: 急変前後の風向(16方位)の組の数(0は省く)   a_front: B の各条件の事例期間中に起きた急変の割合(11〜3月)
"""
import sys, json, csv
ROOT = sys.argv[1]; D = json.load(open(f'{ROOT}/3_explorer/page/data.json')); O = f'{ROOT}/3_explorer/page/csv'
DIR = 'N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW'.split()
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
s, mo, hr, tr, fr = [], [], [], [], []
for st, S in D['A']['stations'].items():
    for key, c in S['combos'].items():
        di, ws, gap, m = key.split('_')
        s.append([st, key, di, ws, {'0': 10, '2': 30, '5': 60}[gap], int(m) * 10, c['n'], c['per'], c['n_winter'], S['years'], S['period']])
        mo += [[st, key, i + 1, v] for i, v in enumerate(c['month'])]
        hr += [[st, key, h, v] for h, v in enumerate(c['hour'])]
        tr += [[st, key, DIR[i], DIR[j], v] for i, row in enumerate(c['trans']) for j, v in enumerate(row) if v]
        fr += [[st, key, bk, v] for bk, v in c['in_front'].items()]
w('a_summary', ['station', 'key', 'dir_diff_deg', 'ws_after_ms', 'change_within_min', 'last_min', 'events', 'per_year', 'events_nov_mar', 'years', 'period'], s)
w('a_month', ['station', 'key', 'month', 'per_year'], mo); w('a_hour', ['station', 'key', 'hour', 'per_year'], hr)
w('a_trans', ['station', 'key', 'before', 'after', 'events'], tr); w('a_front', ['station', 'key', 'bkey', 'during_front_pct'], fr)
