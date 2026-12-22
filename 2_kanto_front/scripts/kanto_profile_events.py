"""上下の風の形と、緩めた温度傾度で、局地前線の候補の事例を作る(案。まだ採用していない)。
時刻ごとの条件(すべて): 温度傾度 上位20%以上・50 km以上・風の差(南風成分か東風成分)2 m/s以上の線がある / ①勝浦の上空600〜1500 m のどこかで南風 ≥ 3 m/s
  ②熊谷の地上の南風成分 < 1 m/s / ③熊谷の上空900〜2700 m のどこかで南風 ≥ 1 m/s。上空の観測がない時刻は、①③のうち観測がない方を問わない。
事例: 条件を満たす時刻が6時間以上続く(1時間の途切れは可)。
除く期間: 2014-01-10 10時〜03-27 16時(熊谷と勝浦の両方の上空の観測がない。ユーザー判断 2026-12-22)。
出力: <data>/profile_events.csv(old = 重なる今の226事例の番号、new = 重なりなし、cad = 論文の方法の CAD と重なる、nokat/nokum = 上空の観測がない時刻の割合)
使い方: python3 kanto_profile_events.py <data>"""
import sys
import numpy as np, pandas as pd
from kanto_profile_runs import flags
from kanto_profile_eval import truth, hit, events
GAP = (pd.Timestamp('2014-01-10 10:00'), pd.Timestamp('2014-03-27 16:00'))

if __name__ == '__main__':
    D = sys.argv[1]; f = flags(D); T = truth(D); R = pd.read_csv(f'{D}/profile_runs.csv.gz', parse_dates=['t']); R = R[(R.pct == 20) & (R.len >= 50) & ((R.dv >= 2) | (R.de >= 2))]
    ge = lambda s, a: (s >= a) | s.isna(); out = (f.index >= GAP[0]) & (f.index <= GAP[1])
    E = events((ge(f.kat, 3) & ge(f.kum, 1) & ~(f.sfc >= 1)).values & np.asarray(f.index.isin(R.t)) & ~out, f.index, 6)
    X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); C = T['CAD85']; span = list(zip(E.start, E.end)); ov = lambda q, a, b: q[(q.start <= b) & (q.end >= a)]
    E['old'] = [';'.join(f'{r.event}' + ('' if pd.isna(r.excluded) else f'(外した: {r.excluded})') for r in ov(X, a, b).itertuples()) for a, b in span]; E['new'] = E.old == ''; E['cad'] = [len(ov(C, a, b)) > 0 for a, b in span]
    E['hours'] = ((E.end - E.start) / pd.Timedelta('1h') + 1).astype(int)
    for k in ('kat', 'kum', 'sfc'): E[k] = [round(f[k][a:b].median(), 1) for a, b in span]
    E['nokat'] = [round(f.kat[a:b].isna().mean(), 2) for a, b in span]; E['nokum'] = [round(f.kum[a:b].isna().mean(), 2) for a, b in span]
    g = R.groupby('t')[['G', 'len']].max().join(R.groupby('t')[['lat', 'lon']].mean()).reindex(f.index)
    for k in g: E[k] = [round(g[k][a:b].median(), 2) for a, b in span]
    E.insert(0, 'no', range(1, len(E) + 1)); E.to_csv(f'{D}/profile_events.csv', index=False)
    inn = lambda q: q[~((q.start >= GAP[0]) & (q.start <= GAP[1]))]   # 答えの方も同じ期間を除く
    print(f'{len(E)}事例、新しい {E.new.sum()}'); print({k: f'{hit(E, inn(v))}/{len(inn(v))}' for k, v in T.items()}); print('今の226(期間を除く)', len(inn(X)), {k: f'{hit(X, inn(v))}/{len(inn(v))}' for k, v in T.items()})
    q = E[(E.nokat > .5) | (E.nokum > .5)]; print('上空の片方がない事例', len(q)); print(q[['no', 'start', 'hours', 'kat', 'kum', 'nokat', 'nokum', 'new', 'old']].to_string(index=False))
