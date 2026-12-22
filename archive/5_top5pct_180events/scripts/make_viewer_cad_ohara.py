"""ビューアの CAD の印を、Ohara and Yamazaki (2024) の方法による CAD(cad_ohara_events.csv)に置きかえる。
180事例のうち、期間が CAD と重なる事例に cad = true と、重なる CAD の期間(cadp、"開始〜終了")を書き込む。
以前の条件(地衡風と内陸の気圧の高まり)で足していた I・gs・gd は消す。
使い方: python3 make_viewer_cad_ohara.py <data> <viewer>
"""
import sys, json
import pandas as pd

D, VW = sys.argv[1:3]
C = pd.read_csv(f'{D}/cad_ohara_events.csv', parse_dates=['start', 'end'])
M = json.load(open(f'{VW}/events.json'))
for e in M['events']:
    for k in ('cad', 'cadp', 'I', 'gs', 'gd'): e.pop(k, None)
    a, b = pd.Timestamp(e['start']), pd.Timestamp(e['end'])
    x = C[(C.start <= b) & (C.end >= a)]
    if len(x):
        e['cad'] = True
        e['cadp'] = '、'.join(f'{r.start:%m/%d %H}時〜{r.end:%m/%d %H}時' for r in x.itertuples())
json.dump(M, open(f'{VW}/events.json', 'w'), ensure_ascii=False, separators=(',', ':'))
print([e['id'] for e in M['events'] if e.get('cad')])
