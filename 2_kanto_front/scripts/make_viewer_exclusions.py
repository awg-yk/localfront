"""ビューアの事例一覧(events.json)に、外した46事例の印と、180事例で分け直した分類(停滞・中間・移動)を書き込む。
外した事例は分類を ex にして、理由(event_exclusions.csv)を ex に入れる。論文の方法の CAD(cadoh)が重なる前線の番号(fr)からも、外した事例を除く。
使い方: python3 make_viewer_exclusions.py <data> <viewer>   (make_viewer_*.py の後に実行)
"""
import sys, json
import pandas as pd
D, V = sys.argv[1:3]
X = pd.read_csv(f'{D}/event_exclusions.csv').set_index('event').excluded.fillna(''); E = pd.read_csv(f'{D}/speed_events.csv').set_index('event')
m = json.load(open(f'{V}/events.json')); n = {}
for e in m['events']:
    i = e['id']
    if e['cls'] == 'cadoh': e['fr'] = [f for f in e.get('fr', []) if X[f] == '']; continue
    if i not in X.index: continue
    e.pop('ex', None)
    if X[i]: e['cls'], e['ex'], e['act'] = 'ex', X[i], None
    elif i in E.index: e['cls'], e['act'] = E['class'][i], round(float(E.activity[i]), 1)
    else: e['cls'], e['act'] = 'none', None
    n[e['cls']] = n.get(e['cls'], 0) + 1
json.dump(m, open(f'{V}/events.json', 'w'), ensure_ascii=False, separators=(',', ':')); print(n, 'CAD の印', sum(bool(e.get('cad')) for e in m['events'] if e['cls'] != 'cadoh'), 'CAD と重なる前線', sum(bool(e.get('fr')) for e in m['events'] if e['cls'] == 'cadoh'))
