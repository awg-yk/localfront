"""方法2(地点を通った時刻)で、前線の西側と東側の動き方の違いを数える(明瞭な前線226事例、16冬、時別値)。

【通過】 kanto_passage_speed_hourly.py の passages_hourly.csv(地点と前線の距離の符号が変わり、その1時間の気温が向きどおりに
        1 ℃以上変わったもの)。暖かい空気が来た通過 = 前進、冷たい空気が来た通過 = 後退。
【西と東】 地点の経度で分ける。分け目は東経140.0°(方法1で前線を半分に分けた経度の中央値140.02°にほぼ同じ)。
【区切り】 方法1(kanto_ew_motion.py)と同じく、事例の中の各正時 t について、t の3時間前から t までの3時間。
        西側・東側それぞれ、その3時間に「前進の通過だけ」「後退の通過だけ」「両方」「通過なし」に分ける。
        方法2では、止まっている前線は地点を通らないので「通過なし」になる(前線がない場合とは区別できない)。
【速さ】 passage_speed_hourly.csv(近くの5地点以上で平面を当てはめた速さ)を、西・東と前進・後退に分けて比べる。
【方法1との対応】 同じ事例・同じ時刻の、方法1の西側・東側の判定(ew_motion_hourly.csv)と並べる。
出力: <data>/ew_passage_summary.md
使い方: python3 kanto_ew_passage.py <stations.csv> <data>
"""
import sys
import numpy as np, pandas as pd
from kanto_common import load_stations

LON0, W_H = 140.0, 3
S = load_stations(sys.argv[1]); D = sys.argv[2]
P = pd.read_csv(f'{D}/passages_hourly.csv', parse_dates=['t']); P['east'] = P.station.map(lambda n: S[n][1] >= LON0)
O = pd.read_csv(f'{D}/passage_speed_hourly.csv'); O['east'] = O.station.map(lambda n: S[n][1] >= LON0)
E = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end'])
M1 = pd.read_csv(f'{D}/ew_motion_hourly.csv', parse_dates=['t']).set_index(['event', 't'])


def side(q):
    w, c = q.warm.any(), (~q.warm).any()
    return 'both' if w and c else 'advance' if w else 'retreat' if c else 'none'


rows = []
for _, r in E.iterrows():
    pe = P[P.event == r.event]
    for t in pd.date_range(r.start + pd.Timedelta(hours=W_H), r.end, freq='h'):
        q = pe[(pe.t > t - pd.Timedelta(hours=W_H)) & (pe.t <= t)]
        d = dict(event=r.event, t=t, west=side(q[~q.east]), east=side(q[q.east]))
        if (r.event, t) in M1.index: d['m1_west'], d['m1_east'] = M1.loc[(r.event, t), ['west', 'east']]
        rows.append(d)
R = pd.DataFrame(rows)
JP = dict(advance='前進', retreat='後退', stall='停滞', none='通過なし', both='前進と後退の両方')
cats = ['advance', 'retreat', 'both', 'none']
L = ['# 方法2(地点を通った時刻)での、前線の西側と東側の動き方(明瞭な前線226事例、16冬)', '',
     f'西と東の分け目: 東経{LON0}°。3時間の区切り {len(R)} 時間(方法1と同じ時刻)。', '',
     '## 西側と東側の組み合わせ(時間)', '', '| 西側 \\ 東側 | ' + ' | '.join(JP[c] for c in cats) + ' |', '|---' * (len(cats) + 1) + '|']
for w in cats:
    L.append(f'| {JP[w]} | ' + ' | '.join(f'{((R.west == w) & (R.east == e)).sum()}' for e in cats) + ' |')
mv = R[(R.west != 'none') | (R.east != 'none')]
L += ['', f'- どちらかに通過がある時間 {len(mv)}({len(mv) / len(R) * 100:.0f}%)。そのうち:',
      f'  - 片方だけに通過 {((mv.west == "none") ^ (mv.east == "none")).sum()}(東だけ {((mv.west == "none") & (mv.east != "none")).sum()}、西だけ {((mv.west != "none") & (mv.east == "none")).sum()})',
      f'  - 両側で同じ向き {((mv.west == mv.east) & mv.west.isin(["advance", "retreat"])).sum()}(前進 {((mv.west == "advance") & (mv.east == "advance")).sum()}、後退 {((mv.west == "retreat") & (mv.east == "retreat")).sum()})',
      f'  - 西が後退・東が前進 {((mv.west == "retreat") & (mv.east == "advance")).sum()}(事例 {mv[(mv.west == "retreat") & (mv.east == "advance")].event.nunique()})、'
      f'西が前進・東が後退 {((mv.west == "advance") & (mv.east == "retreat")).sum()}(事例 {mv[(mv.west == "advance") & (mv.east == "retreat")].event.nunique()})', '']
L += ['## 通過の回数と速さ(西・東 × 前進・後退)', '', '| | 通過の回数 | 速さが出せた回数 | 速さの中央値 (km/h) |', '|---|---|---|---|']
for e_, en in ((False, '西'), (True, '東')):
    for w_, wn in ((True, '前進(暖かい空気が来た)'), (False, '後退(冷たい空気が来た)')):
        n = ((P.east == e_) & (P.warm == w_)).sum(); o = O[(O.east == e_) & (O.warm == w_)].speed
        L.append(f'| {en}側・{wn} | {n} | {len(o)} | {o.median():.1f} |')
c = R.dropna(subset=['m1_west'])
L += ['', '## 方法1の判定と並べる(同じ時刻、方法1で西・東の判定ができた時間)', '',
      '| 方法1: 西 / 東 | 時間 | 方法2: 西に前進の通過 | 西に後退の通過 | 東に前進の通過 | 東に後退の通過 | 両側とも通過なし |', '|---|---|---|---|---|---|---|']
for w_, e_ in (('stall', 'advance'), ('advance', 'stall'), ('retreat', 'stall'), ('stall', 'retreat'), ('retreat', 'advance'), ('advance', 'retreat'),
               ('advance', 'advance'), ('retreat', 'retreat'), ('stall', 'stall')):
    x = c[(c.m1_west == w_) & (c.m1_east == e_)]
    if not len(x): continue
    pc = lambda m: f'{m.mean() * 100:.0f}%'
    L.append(f'| {JP[w_]} / {JP[e_]} | {len(x)} | {pc(x.west.isin(["advance", "both"]))} | {pc(x.west.isin(["retreat", "both"]))} | '
             f'{pc(x.east.isin(["advance", "both"]))} | {pc(x.east.isin(["retreat", "both"]))} | {pc((x.west == "none") & (x.east == "none"))} |')
open(f'{D}/ew_passage_summary.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
