"""ビューアの CAD の候補(No.930〜949)に、内陸の高まり I と、最終の条件(等圧線の条件 かつ I ≥ 0.5 hPa)を満たすかを書き込む。
events.json の cls 'cad'(と I だけ満たす 'cadIonly')の事例に I(hPa)と cadI(true/false)を足す。開始時刻で cad_events_final.csv と対応させる。
使い方: python3 make_viewer_cad_tag.py <data> <viewer>
"""
import sys, json
import pandas as pd

D, VW = sys.argv[1:3]
C = pd.read_csv(f'{D}/cad_events_final.csv')
C['key'] = C.start.str[:13]
k = C.set_index('key')
M = json.load(open(f'{VW}/events.json'))
n = 0
for e in M['events']:
    if e.get('cls') not in ('cad', 'cadIonly'): continue
    r = k.loc[e['start'][:13]]
    e['I'] = round(float(r.I), 2); e['cadI'] = bool(r.cad_I); n += 1
    e['gs'] = round(float(r.gs), 1); e['gd'] = int(round(float(r.gd)))
json.dump(M, open(f'{VW}/events.json', 'w'), ensure_ascii=False, separators=(',', ':'))
print(n, 'events tagged;', sum(e.get('cadI', False) for e in M['events']), 'pass')
