"""試し(2026-12-23、ユーザーの質問): 南の型の、館山の地上の条件と勝浦の上空の条件は同じことを言っているか。どちらかを外すと事例がどう変わるか。
使い方(2_kanto_front/scripts で): PYTHONPATH=. python3 ../../archive/4_condition_tests/scripts/kanto_warm_side_redundancy_test.py <data>"""
import sys
import numpy as np, pandas as pd
import kanto_profile_events as PE
from kanto_profile_runs import flags
from kanto_profile_eval import truth, hit, events
D = sys.argv[1]; f = flags(D); miss = PE.missing(D); out = (f.index >= PE.GAP[0]) & (f.index <= PE.GAP[1]); R = pd.read_csv(f'{D}/profile_runs.csv.gz', parse_dates=['t']); L = {t: R.iloc[PE.front_lines(D, t)[3]] for t in PE.LINE}
base = {t: PE.shape_ok(f, '東').values & np.asarray(f.index.isin(L[t].t)) & ~out for t in PE.LINE}   # 線と熊谷の条件だけ
h = base['南'] & f.katm.notna().values; k, t = (f.katm >= 2)[h], f.sea_s[h]
print('南の型の線と熊谷の条件を満たす時刻(勝浦の上空の観測あり)', h.sum()); print(pd.crosstab(t.rename('館山の地上'), k.rename('勝浦の上空'))); print(f'館山を満たすとき勝浦も {k[t].mean():.0%}、勝浦を満たすとき館山も {t[k].mean():.0%}')
def build(up, sf):
    q = {}
    for ty in PE.LINE:
        on = base[ty] & (((f.katm >= 2) | f.katm.isna()).values if ty == '南' and up else True); E = events(on, f.index, PE.DUR); E = E[~(np.array([miss[a:b].mean() for a, b in zip(E.start, E.end)]) > PE.MISS_MAX)].reset_index(drop=True); E = E[PE.cold_types(D, f, E, ty).ctype != 2].reset_index(drop=True)
        if ty == '南' and sf: E = E[PE.sea_wind(f, E) >= PE.SEA_SHARE].reset_index(drop=True)
        q[ty] = E
    return PE.union(q), len(q['南'])
ov = lambda E, Q: np.array([bool(((Q.start <= b) & (Q.end >= a)).any()) for a, b in zip(E.start, E.end)], bool)
X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); l = X.label.fillna(''); good = X[X.excluded.isna() & l.str.contains('局地前線に見える|^局地前線\\(|^CAD|暖域内の局地前線\\(|による局地前線|影響を受けた局地前線')]; TR = truth(D)
O = {'両方(今)': build(1, 1), '館山の地上だけ': build(0, 1), '勝浦の上空だけ': build(1, 0), 'どちらもなし': build(0, 0)}; B = O['両方(今)'][0]; pd.set_option('display.width', 250)
for n, (E, s) in O.items():
    m = [((E.end[i] - E.start[i]) / pd.Timedelta('1h') + 1) for i in range(len(E))]; c = sum(not ((B.start == a) & (B.end == b)).any() for a, b, o in zip(E.start, E.end, ov(E, B)) if o)
    print(f"\n{n}: 南の型 {s}、検出 {len(E)} | 加わる {(~ov(E, B)).sum()} 消える {(~ov(B, E)).sum()} 期間が変わる {c} 時間の中央値 {np.median(m):.0f} | 良い {hit(E, good)}/{len(good)} | " + ' '.join(f'{x} {hit(E, TR[x])}/{len(TR[x])}' for x in ('局地20', '違う10', '総観15', '日:前線', '日:違う', 'CAD85')))
P = pd.read_csv(f'{D}/profile_hourly.csv.gz', index_col=0, parse_dates=True); r = pd.concat(L.values()).groupby('t')[['lat', 'lon']].mean(); J = pd.read_csv(f'{D}/events_226_judged.csv', parse_dates=['start', 'end'])
for n in ('館山の地上だけ', '勝浦の上空だけ'):
    E = O[n][0]; x = E[~ov(E, B)].copy(); a = lambda s: [round(s[p:q].mean(), 1) for p, q in zip(x.start, x.end)]; x['h'] = ((x.end - x.start) / pd.Timedelta('1h') + 1).astype(int); x['勝浦上空の南風'] = a(f.katm); x['館山風速'] = a(P.tat_ws); x['館山南風'] = a(P.tat_v); x['館山西風'] = a(P.tat_u); x['勝浦地上南風'] = a(P.ktu_v); x['熊谷上空'] = a(f.kum); x['lat'] = a(r.lat); x['lon'] = a(r.lon); x['以前の判定'] = [';'.join(J.label[(J.start <= q) & (J.end >= p)].fillna('未').astype(str)) for p, q in zip(x.start, x.end)]; print('\n加わる', n); print(x.drop(columns='end').to_string(index=False))
x = B[~ov(B, O['館山の地上だけ'][0])]; print('\n館山の地上だけで消える', x.to_string(index=False))
ok = P[[f'kum_v{z}' for z in range(300, 3001, 300)]].notna(); mk = (1 - ok.mean(axis=1)).where(ok.any(axis=1).rolling(25, center=True, min_periods=1).max() > 0); miss0 = miss
for mm in (.4, .5, .6):
    miss = mk; PE.MISS_MAX = mm; E = build(0, 1)[0]; a, c = E[~ov(E, B)], B[~ov(B, E)]
    ex = X[X.excluded.notna()]; print(f"\n館山の地上だけ・抜けは熊谷だけで {mm:.0%} まで: 検出 {len(E)}(外したものに重ならない {(~ov(E, ex)).sum()})| 加わる {len(a)} 消える {len(c)} | 良い {hit(E, good)}/{len(good)} | " + ' '.join(f'{n} {hit(E, TR[n])}/{len(TR[n])}' for n in ('局地20', '違う10', '総観15', '日:前線', '日:違う', 'CAD85'))); print('加わる', a.start.dt.strftime('%Y-%m-%d %H').tolist(), a.ty.tolist()); print('消える', [(int(q.event), q.ty) for q in X[ov(X, c)].itertuples()])
print('熊谷の上空の観測が事例の半分以上でない事例(今)', sum(f.kum[p:q].isna().mean() > .5 for p, q in zip(B.start, B.end)))
