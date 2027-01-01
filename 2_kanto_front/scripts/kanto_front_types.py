"""局地前線を、でき方で分ける(2027-01-01、ユーザー「①②③と分類分けしたほうが良い」。岡 修士論文 1.2 節の3つの型。番号は検出の条件①〜④と紛らわしいので名前で呼ぶ)。検出の条件には使わない。
上から順に当てはめる:
  CAD型          = Ohara and Yamazaki (2024) の基準の CAD の期間と重なる
  東風型         = 暖気側の風が北〜東〜南東(0〜157.5°)。岡の3つの型のどれにも当てはまらない残り(CAD の基準には届かない)
  房総不連続線型 = 熊谷の上空1〜2.5 km の風(期間の平均)が 250〜330°(岡 図36 = 河村 1966 の冬の季節風の主方向)
  熱的な型       = 残り(暖気側が南〜西の風で、上空は季節風の向きでない)
  判定できない   = 暖気側は南〜西の風で、熊谷の上空の観測がない
暖気側の風 = 線をはさむ5 ℃以上の組の、暖かいほうの地点の風の平均(warming_or_cooling.csv)。上空の風 = ビューアの JSON の熊谷(1164〜2329 m)。
確かめ: 気圧の並び。西−東 = (名古屋・浜松) − (仙台・小名浜)、南−北 = (八丈島・大島) − (新潟・仙台)、仙台 − (前橋の代わりに 長野・甲府 は標高が高いので使わず) 御前崎。
出力: <data>/front_types.csv と画面。使い方: python3 kanto_front_types.py <data> <viewer>"""
import sys, json
import numpy as np, pandas as pd
D, V = sys.argv[1:3]; LO, HI = 250, 330; NAMES = ['熱的な型', '房総不連続線型', 'CAD型', '東風型', '判定できない']
dr = lambda u, v: np.degrees(np.arctan2(-u, -v)) % 360
E = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']).set_index('event'); E = E[E.excluded.isna() & (E.index < 900)]; W = pd.read_csv(f'{D}/warming_or_cooling.csv').set_index('id'); R = pd.read_csv(f'{D}/winter_events.csv').set_index('event'); S = pd.read_csv(f'{D}/speed_events.csv').set_index('event')
P = pd.read_csv(f'{D}/slp_hourly_surround.csv.gz', parse_dates=['time']).set_index('time'); m = lambda *n: P[list(n)].mean(axis=1); WE, SN, NE = m('名古屋', '浜松') - m('仙台', '小名浜'), m('八丈島', '大島') - m('新潟', '仙台'), P['仙台'] - P['御前崎']; o = []
for i, r in E.iterrows():
    e = json.load(open(f'{V}/ev_{i}.json')); p = e['prof'] and e['prof'].get('熊谷'); u = v = np.nan
    if p:
        f = [a['in'] for a in e['frames']]; h = [1000 <= z <= 2400 for z in e['ph']]; u, v = [np.nanmean(np.array([[np.nan if x is None else x / 10 for x in q] for q in p[k]], float)[f][:, h]) for k in ('u', 'v')]
    a, w = dr(u, v), dr(W.wu[i], W.wv[i]); t = 2 if r.cad > 0 else 3 if w <= 157.5 else 4 if not a == a else 1 if LO <= a <= HI else 0
    o.append(dict(event=i, type=NAMES[t], upper_dir=round(a), upper_ws=round(np.hypot(u, v), 1), warm_dir=round(w), cold_dir=round(dr(W.cu[i], W.cv[i])), p_we=WE[r.start:r.end].mean(), p_sn=SN[r.start:r.end].mean(), p_ne=NE[r.start:r.end].mean(), winter=R.winter[i], confirmed=isinstance(r.label, str), month=r.start.month, dt=r.dt_max, net=S.net_speed.get(i), act=S.activity.get(i)) if a == a else dict(event=i, type=NAMES[t], warm_dir=round(w), cold_dir=round(dr(W.cu[i], W.cv[i])), p_we=WE[r.start:r.end].mean(), p_sn=SN[r.start:r.end].mean(), p_ne=NE[r.start:r.end].mean(), confirmed=isinstance(r.label, str), month=r.start.month, dt=r.dt_max, net=S.net_speed.get(i), act=S.activity.get(i)))
O = pd.DataFrame(o); O.round(2).to_csv(f'{D}/front_types.csv', index=False)
g = O.groupby('type'); print(g[['upper_ws', 'p_we', 'p_sn', 'p_ne', 'dt', 'net', 'act']].median().round(1).assign(n=g.size(), 確認=g.confirmed.sum()).reindex(NAMES).to_string())
print('西−東 が 2 hPa 以上', g.p_we.apply(lambda x: (x >= 2).mean()).round(2).to_dict()); q = O[O.type == NAMES[1]]; print('房総: 上空10 m/s 未満', (q.upper_ws < 10).sum(), '西高東低でない(西−東<=0)', (q.p_we <= 0).sum()); print('南−北 が 6 hPa 以上(日本海側が低い)', g.p_sn.apply(lambda x: (x >= 6).mean()).round(2).to_dict())
print('前の37事例の型', O[O.event.isin([5, 23, 24, 25, 50, 52, 65, 89, 90, 92, 93, 101, 102, 107, 112, 115, 121, 144, 148, 150, 155, 156, 159, 175, 206, 221, 225, 239, 241, 242, 253, 260, 275, 278, 282, 285, 286])].type.value_counts().to_dict()); print('風向の境を±10°動かすと', [(a, b, int(((O.type.isin(NAMES[:2])) & O.upper_dir.between(a, b)).sum())) for a, b in ((240, 340), (250, 330), (260, 320))]); print(pd.crosstab(O.type, O.month))
