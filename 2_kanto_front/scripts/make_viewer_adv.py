"""ビューアの熊谷の上空の風につける、暖気移流・寒気移流の帯の値を書き出す。値は kanto_front_passage_kum.series の A(約700 → 1000 m の風の回り方から、K/h。正 = 暖気移流)と同じ。
出力: <viewer>/adv.json = {事例番号: [毎時の移流 × 100(整数、欠測は null)]}。時刻の並びは ev_<番号>.json の frames と同じ
使い方: python3 make_viewer_adv.py <data> <viewer>"""
import sys, json
import pandas as pd
from kanto_front_passage_kum import series
D, V = sys.argv[1:3]; A = series(D).A; o = {}
for e in json.load(open(f'{V}/events.json'))['events']:
    J = json.load(open(f"{V}/ev_{e['id']}.json"))
    if not (J.get('prof') or {}).get('熊谷'): continue
    x = A.reindex(pd.to_datetime([f['t'] for f in J['frames']])); o[e['id']] = [None if v != v else round(v * 100) for v in x]
json.dump(o, open(f'{V}/adv.json', 'w'), separators=(',', ':')); n = sum(map(len, o.values())); print(len(o), '事例', n, '時刻  欠測', sum(v is None for x in o.values() for v in x))
