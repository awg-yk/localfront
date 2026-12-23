"""試し(2026-12-23 ユーザーの提案): 東の型の条件から銚子の風を外すとどうなるか。かわりに、前線の線のすぐ暖気側(15 km)の風が東寄りか(南の型の「暖気側の風が南寄り」と同じ決め方)も比べる。6時間以上は変えない。
使い方(2_kanto_front/scripts から): PYTHONPATH=. python3 <この場所> ../data <trial の data> <warmwind.pkl = 線ごとの暖気側の風。kanto_warm_side_wind_lines.py の出力>"""
import sys
import numpy as np, pandas as pd
import kanto_grid as K, kanto_profile_events as Q
from kanto_profile_runs import flags
from kanto_profile_eval import truth, hit, events
D, TD, WP = sys.argv[1:4]; f = flags(D); T = truth(D); R = pd.read_csv(f'{D}/profile_runs.csv.gz', parse_dates=['t']); m = Q.missing(D); W = pd.read_pickle(WP)
out = (f.index >= Q.GAP[0]) & (f.index <= Q.GAP[1]); wind = f.sea_e >= Q.SEA_E; common = ((f.kum >= 1) | f.kum.isna()) & ~(f.sfc >= 1) & ~(f.sfcu <= -1)
at = lambda t: np.asarray(f.index.isin(t)) & ~out; eastR = R.iloc[Q.front_lines(D, '東')[3]]; We = W[K.east_line(W)]; print('東の型の線がある時刻', eastR.t.nunique(), ' 暖気側の風の表では', We.t.nunique())
def fin(ok, ty, share=0):
    E = events(np.asarray(ok), f.index, 6); E = E[~(np.array([m[a:b].mean() for a, b in zip(E.start, E.end)]) > Q.MISS_MAX)].reset_index(drop=True); E = E[Q.cold_types(D, f, E, ty).ctype != 2].reset_index(drop=True)
    if ty == '南': E = E[Q.sea_wind(f, E) >= Q.SEA_SHARE]
    if share: E = E[np.array([wind[a:b].mean() for a, b in zip(E.start, E.end)]) >= share]
    return E.reset_index(drop=True)
S = fin(np.asarray(Q.shape_ok(f, '南')) & at(R.iloc[Q.front_lines(D, '南')[3]].t), '南'); J = pd.read_csv(f'{TD}/event_exclusions.csv', parse_dates=['start', 'end']); C = T['CAD85']; g = {k: v for k, v in T.items() if k != '今の180'}
ov = lambda E, a, b: bool(((E.start <= b) & (E.end >= a)).any()); O, N = [], {}
def add(n, e):
    E = Q.union({'南': S, '東': e}); new = E[[not ov(J, a, b) for a, b in zip(E.start, E.end)]].copy(); N[n] = new; h = pd.concat([pd.Series(pd.date_range(a, b, freq='h')) for a, b in zip(new.start, new.end)]) if len(new) else pd.Series([], dtype='datetime64[ns]')
    O.append({'東の型の風': n, '事例': len(E), '東': len(e), **{k: f'{hit(E, v)}/{len(v)}' for k, v in g.items()}, '新しい': len(new), 'うちCAD': sum(ov(C, a, b) for a, b in zip(new.start, new.end)), '夜(18〜8時)の割合': round(((h.dt.hour >= 18) | (h.dt.hour <= 8)).mean(), 2) if len(h) else None, '長さ': (new.end - new.start).median() / pd.Timedelta('1h') + 1 if len(new) else None})
add('銚子が毎時(今)', fin(common & wind & at(eastR.t), '東')); add('銚子が半分以上', fin(common & at(eastR.t), '東', .5)); add('銚子を外す', fin(common & at(eastR.t), '東'))
for u in (0, 1, 2, 3): add(f'銚子を外し、線の暖気側の東風 ≥ {u}', fin(common & at(We[-We.wu >= u].t), '東'))
pd.options.display.width = 260; pd.options.display.max_columns = 40; print(pd.DataFrame(O).to_string(index=False))
P = pd.read_csv(f'{D}/profile_hourly.csv.gz', index_col=0, parse_dates=True); x = N['銚子を外す'].copy(); hr = We.groupby('t').wu.min()
x['銚子の東風'] = [round(f.sea_e[a:b].median(), 1) for a, b in zip(x.start, x.end)]; x['線の東風'] = [round(-hr[a:b].median(), 1) for a, b in zip(x.start, x.end)]; x['CAD'] = [ov(C, a, b) for a, b in zip(x.start, x.end)]
print(x.groupby('CAD')[['銚子の東風', '線の東風']].describe().round(1).T.to_string()); print('銚子の東風が1 m/s 未満', (x['銚子の東風'] < 1).sum(), '/', len(x))
for v in ('違う10', '日:違う'): print(v, [str(a)[:13] for a, b in zip(T[v].start, T[v].end) if ov(x, a, b)])
z = We.t.unique(); q = eastR[~eastR.t.isin(z)].t.unique(); print('暖気側の風の表にない時刻のうち 熊谷の条件を満たす', int(common.reindex(q).sum()), ' 銚子3以上', int(wind.reindex(q).sum()))
h = N['銚子が半分以上']; print('外すとさらに入る', [(str(a)[:13], str(b)[5:13], f'銚子の中央値{f.sea_e[a:b].median():.1f}', f'3以上{wind[a:b].mean():.0%}', 'CAD' if ov(C, a, b) else '') for a, b in zip(x.start, x.end) if not ov(h, a, b)])
if len(sys.argv) > 4: X = pd.read_csv(sys.argv[4], parse_dates=['start', 'end']); print('前の216から戻る', [int(r.event) for r in X[X.excluded.isna()].itertuples() if ov(x, r.start, r.end)])
