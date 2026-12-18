"""南北向きの線(沿岸前線・CAD のような前線)を、今の条件が見逃していないかを調べる。

きっかけ: 見逃し候補の No.902(2018-03-21 夜)と No.903(2023-02-10 朝)は、海岸沿いに南北向きの線があり、
海側が暖かく陸側が冷たい北風だった。天気図では関東に気圧の尾根があり、CAD に近い形(ユーザー確認)。
今の条件(南風成分の差 ≥ 2 m/s)は、東西向きの線を前提にしているので、南北向きの線では差が出にくい。

データ: ew_warm_lines.csv(kanto_ew_warm.py)。上位5%・50 km以上の線(16冬の11〜3月)ごとに、
  dv = 南風成分の差、conv = 線に直角な向きの収束(暖かい側の風 − 冷たい側の風 を、暖かい側へ向く向きで測り、符号を反転)、
  az = 線の向き(0° = 南北向き、90° = 東西向き)。
比べる条件(線ごと):
  今      : dv ≥ 2
  今+南北 : dv ≥ 2、または(南北向きの線[az が 0〜30° か 150〜180°]で conv ≥ 2)
事例 = 条件を満たす線がある時刻が3時間以上続く(1時間の途切れは可)。今の事例と重ならない事例を「新しく拾う事例」とする。
確かめ: 目視の日(2023/24冬)と、東京で雪や雪予報があった南岸低気圧の日(Claude の記憶による一覧、天気図での確認が必要)。
出力: <data>/ns_front_events.csv、ns_front_summary.md
使い方: python3 kanto_ns_front.py <data>
"""
import sys
import numpy as np, pandas as pd
from kanto_grid_cells import event_spans

D = sys.argv[1]
L = pd.read_csv(f'{D}/ew_warm_lines.csv', parse_dates=['t'])
L['ns'] = (L.az <= 30) | (L.az >= 150)
RULES = {'今': L.dv >= 2, '今+南北': (L.dv >= 2) | (L.ns & (L.conv >= 2))}
IDX = pd.date_range('2009-11-01 01:00', '2025-04-01 00:00', freq='h'); INW = IDX.month.isin([11, 12, 1, 2, 3])
SNOW = ['2013-01-14', '2014-02-08', '2014-02-14', '2016-01-18', '2018-01-22', '2018-03-21', '2020-03-29',
        '2022-01-06', '2022-02-10', '2023-02-10', '2024-02-05']   # 東京で雪・雪予報の南岸低気圧の日(記憶による。要確認)
lab = pd.read_csv(f'{D}/front_event_labels.csv'); lab = lab[lab.date.str.len() == 10]


def events(sel):
    return pd.DataFrame(event_spans(pd.Series(IDX.isin(L[sel].t.unique()) & INW, index=IDX), 3, 1), columns=['start', 'end'])


def days(E):
    return {d.strftime('%Y-%m-%d') for a, b in zip(E.start, E.end) for d in pd.date_range(a.normalize(), b.normalize())}


EV = {k: events(v) for k, v in RULES.items()}
M = ['# 南北向きの線(沿岸前線・CAD のような前線)の見逃し', '',
     f'上位5%・50 km以上の線 {len(L)} 本のうち、南北向き(az 0〜30°・150〜180°)は {L.ns.sum()} 本({L.ns.mean() * 100:.0f}%)。', '',
     '| 線の向き | 本数 | 今の条件(dv ≥ 2)を満たす | conv ≥ 2 を満たす |', '|---|---|---|---|']
for k, x in (('南北向き', L[L.ns]), ('東西向き(az 60〜120°)', L[(L.az >= 60) & (L.az <= 120)]), ('すべて', L)):
    M.append(f'| {k} | {len(x)} | {(x.dv >= 2).mean() * 100:.0f}% | {(x.conv >= 2).mean() * 100:.0f}% |')
M += ['', '| 条件 | 事例数 | 1冬あたり | 目視の前線の日(11) | 目視の前線でない日(7) | 南岸低気圧の日(' + str(len(SNOW)) + ') |', '|---|---|---|---|---|---|']
for k, E in EV.items():
    d = days(E); f = lab[lab.label == 'front'].date; n = lab[lab.label == 'not_front'].date
    M.append(f'| {k} | {len(E)} | {len(E) / 16:.1f} | {sum(x in d for x in f)} | {sum(x in d for x in n)} | {sum(x in d for x in SNOW)} |')
now, new = EV['今'], EV['今+南北']
new['overlap_now'] = [((now.start <= b) & (now.end >= a)).any() for a, b in zip(new.start, new.end)]
add = new[~new.overlap_now].copy()
rows = []
for a, b in zip(add.start, add.end):
    x = L[L.ns & (L.conv >= 2) & (L.dv < 2) & (L.t >= a) & (L.t <= b)]
    rows.append(dict(dur=int((b - a) / pd.Timedelta('1h')) + 1, conv=round(x.conv.median(), 1), dv=round(x.dv.median(), 1),
                     G=round(x.G.median(), 1), lat=round(x.lat.median(), 2), lon=round(x.lon.median(), 2),
                     warm=x.warm.mode()[0] if len(x) else '', cold=x.cold.mode()[0] if len(x) else '', start_hour=a.hour,
                     snow=any(s in days(pd.DataFrame(dict(start=[a], end=[b]))) for s in SNOW)))
add = pd.concat([add.reset_index(drop=True), pd.DataFrame(rows)], axis=1).drop(columns='overlap_now')
add.assign(start=add.start.dt.strftime('%Y-%m-%d %H'), end=add.end.dt.strftime('%Y-%m-%d %H')).to_csv(f'{D}/ns_front_events.csv', index=False)
M += ['', f'## 新しく拾う事例(今の事例と重ならない): {len(add)}(1冬 {len(add) / 16:.1f})', '',
      f'継続時間の中央値 {add.dur.median():.0f} 時間、6時間以上 {(add.dur >= 6).sum()}。開始が18〜5時 {((add.start_hour >= 18) | (add.start_hour < 6)).mean() * 100:.0f}%。'
      f'暖かい側の風向: ' + '、'.join(f'{k} {v}' for k, v in add.warm.value_counts().items()) + '。', '',
      '南岸低気圧の日ごとの検出(今 / 今+南北):']
for s in SNOW:
    M.append(f'- {s}: {"あり" if s in days(now) else "なし"} / {"あり" if s in days(new) else "なし"}')
M += ['', '新しく拾う事例(継続の長い順、上位20):', '', add.sort_values('dur', ascending=False).head(20)
      .assign(start=lambda x: x.start.dt.strftime('%Y-%m-%d %H'), end=lambda x: x.end.dt.strftime('%m-%d %H')).to_string(index=False)]
open(f'{D}/ns_front_summary.md', 'w').write('\n'.join(M)); print('\n'.join(M))
