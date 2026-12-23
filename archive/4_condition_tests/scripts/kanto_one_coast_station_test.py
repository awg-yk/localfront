"""試し(2026-12-23、ユーザーの質問): 南の型の海岸の風(館山か勝浦が 3 m/s 以上で北寄りでない、半分以上の時刻)を、1地点だけで見たら事例がどう変わるか。ほかの条件は暫定のまま。
使い方(2_kanto_front/scripts で): PYTHONPATH=. python3 ../../archive/4_condition_tests/scripts/kanto_one_coast_station_test.py <data>"""
import sys
import numpy as np, pandas as pd
import kanto_profile_events as PE
from kanto_profile_runs import flags
SEA_S = 3   # この試しをしたときの条件(館山か勝浦が 3 m/s 以上)
from kanto_profile_eval import truth, hit, events
D = sys.argv[1]; f = flags(D); P = pd.read_csv(f'{D}/profile_hourly.csv.gz', index_col=0, parse_dates=True); miss = PE.missing(D); out = (f.index >= PE.GAP[0]) & (f.index <= PE.GAP[1]); R = pd.read_csv(f'{D}/profile_runs.csv.gz', parse_dates=['t'])
q = {}
for ty in PE.LINE:
    r = R.iloc[PE.front_lines(D, ty)[3]]; E = events(PE.shape_ok(f, ty).values & np.asarray(f.index.isin(r.t)) & ~out, f.index, PE.DUR); E = E[~(np.array([miss[a:b].mean() for a, b in zip(E.start, E.end)]) > PE.MISS_MAX)].reset_index(drop=True); q[ty] = E[PE.cold_types(D, f, E, ty).ctype != 2].reset_index(drop=True)
S = q['南']; hrs = ((S.end - S.start) / pd.Timedelta('1h') + 1).astype(int)
w = lambda s, v=SEA_S: (P[f'{s}_ws'] >= v) & (P[f'{s}_v'] >= 0)
sh = lambda m: np.array([m[a:b].mean() for a, b in zip(S.start, S.end)])
ov = lambda E, Q: np.array([bool(((Q.start <= b) & (Q.end >= a)).any()) for a, b in zip(E.start, E.end)], bool)
X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); l = X.label.fillna(''); good = X[l.str.contains('局地前線に見える|^局地前線\\(|^CAD|暖域内の局地前線\\(|による局地前線|影響を受けた局地前線')]; bad = X[X.excluded.notna() | l.str.contains('難しい|局地前線ではない')]; TR = truth(D)
O = {'館山か勝浦 3 m/s': w('tat') | w('ktu'), '勝浦だけ 3 m/s': w('ktu'), '勝浦だけ 2.5 m/s': w('ktu', 2.5), '勝浦だけ 2 m/s': w('ktu', 2), '館山だけ 3 m/s': w('tat'), '館山だけ 2.5 m/s': w('tat', 2.5), '館山だけ 2 m/s': w('tat', 2), '館山か勝浦 2 m/s': w('tat', 2) | w('ktu', 2), '条件なし': pd.Series(True, f.index)}; U = {}
print('南の型(海岸の風の前)', len(S), ' 前線の時刻の欠測', {s: int(P[f'{s}_ws'].isna().sum()) for s in ('tat', 'ktu')})
for k, m in O.items():
    s = S[sh(m) >= PE.SEA_SHARE].reset_index(drop=True); E = U[k] = PE.union({'南': s, '東': q['東']}); B = U['館山か勝浦 3 m/s']; print(f"{k}: 南の型 {len(s)}、まとめて {len(E)} | 加わる {(~ov(E, B)).sum()} 消える {(~ov(B, E)).sum()} | 目で見た 良い {hit(E, good)}/{len(good)} 外した {hit(E, bad)}/{len(bad)} | " + ' '.join(f'{n} {hit(E, TR[n])}/{len(TR[n])}' for n in ('局地20', '違う10', '総観15', '日:前線', '日:違う', 'CADよい5', 'CAD85')))
pd.set_option('display.width', 250); mean = lambda c, a, b: round(P[c][a:b].mean(), 1)
for k in ('勝浦だけ 3 m/s', '勝浦だけ 2 m/s', '館山だけ 3 m/s', '館山だけ 2 m/s'):
    x = X[~ov(X, U[k])].copy()
    for s in ('tat', 'ktu'): x[s + '風速'] = [mean(f'{s}_ws', a, b) for a, b in zip(x.start, x.end)]; x[s + '南風'] = [mean(f'{s}_v', a, b) for a, b in zip(x.start, x.end)]; x[s + '西風'] = [mean(f'{s}_u', a, b) for a, b in zip(x.start, x.end)]
    print('\n消える', k, len(x), ' 残した事例のうち', x.excluded.isna().sum()); print(x[['event', 'start', 'hours', 'lat', 'lon', 'tat風速', 'tat南風', 'tat西風', 'ktu風速', 'ktu南風', 'ktu西風', 'label', 'excluded']].to_string(index=False) if k[:2] == '勝浦' or '2 m' in k else x[['event', 'start', 'lat', 'ktu風速', 'ktu南風', 'label']].to_string(index=False))
B = U['館山か勝浦 3 m/s']
for k in ('勝浦だけ 2 m/s', '館山だけ 2 m/s', '館山か勝浦 2 m/s', '条件なし'):
    x = U[k][~ov(U[k], B)].copy(); r = R.iloc[PE.front_lines(D)[3]].groupby('t')[['lat', 'lon', 'G']].mean()
    for s in ('tat', 'ktu'):
        for c in ('ws', 'v', 'u'): x[f'{s}_{c}'] = [mean(f'{s}_{c}', a, b) for a, b in zip(x.start, x.end)]
    for c in ('lat', 'lon'): x[c] = [round(r[c][a:b].mean(), 2) for a, b in zip(x.start, x.end)]
    print('\n加わる', k); print(x.to_string(index=False))
s = S[sh(O['館山か勝浦 3 m/s']) >= .5]; h = np.zeros(len(f), bool)
for a, b in zip(s.start, s.end): h |= (f.index >= a) & (f.index <= b)
print('\n南の型の事例中の時刻', h.sum(), '風速の中央値', {x: P[f'{x}_ws'][h].median() for x in ('tat', 'ktu')}, '北寄りでない割合', {x: round((P[f'{x}_v'][h] >= 0).mean(), 2) for x in ('tat', 'ktu')}, '3 m/s以上で北寄りでない', {x: round(w(x)[h].mean(), 2) for x in ('tat', 'ktu')}, '勝浦2 m/s', round(w('ktu', 2)[h].mean(), 2))
W = w('ktu', 2); E = U['勝浦だけ 2 m/s']; k = X[X.excluded.isna()]; print('289のうち残る', ov(k, E).sum(), ' 期間が変わる', sum(not ((B.start == a) & (B.end == b)).any() for a, b in zip(E.start, E.end)))
