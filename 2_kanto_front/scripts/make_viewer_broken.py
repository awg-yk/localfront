"""ビューアの事例一覧(events.json)に、前線の線が飛び飛びの事例(180事例のうち score の上位1/4、47事例)の印 br を書き込む。先に目で確認するため。
br = {s: 飛び飛びの度合い(0〜1), a: 2つ以上に分かれる時刻 %, b: 次の時刻に離れた場所へ移る割合 %, c: 線のない時刻 %, v: 勝浦の上空300〜1500 m の南風(期間の中央値、m/s。観測がなければ null)}
使い方: python3 make_viewer_broken.py <data> <viewer>   (make_viewer_exclusions.py と kanto_line_continuity.py の後に実行)
"""
import sys, json
import pandas as pd
D, V = sys.argv[1:3]; O = pd.read_csv(f'{D}/line_continuity.csv').set_index('event'); A = O[O.excluded.isna()]; A = A[A.score >= A.score.quantile(.75)]
m = json.load(open(f'{V}/events.json')); n = n5 = 0
for e in m['events']:
    e.pop('br', None)
    if e['cls'] == 'cadoh' or e['id'] not in A.index: continue
    r = A.loc[e['id']]; v = None if pd.isna(r.v_katsuura) else round(float(r.v_katsuura), 1)
    e['br'] = dict(s=round(float(r.score), 3), a=round(r.split * 100), b=round(r.jump * 100), c=round(r.gap * 100), v=v); n += 1; n5 += v is not None and v < 5
json.dump(m, open(f'{V}/events.json', 'w'), ensure_ascii=False, separators=(',', ':')); print('飛び飛び', n, 'うち南風5 m/s未満', n5)
