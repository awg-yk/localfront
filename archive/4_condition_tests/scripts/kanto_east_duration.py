"""試し(2026-12-23 ユーザーの指摘): CAD は南岸低気圧が足早に動くので、東の型の「銚子の東風 3 m/s 以上が6時間以上」は厳しいか。
東の型だけ、続く時間(3〜6時間)と銚子の風の満たし方(毎時 / 事例の半分以上の時刻)を変えて、南の型(今のまま)とまとめた事例を比べる。
使い方(2_kanto_front/scripts から): PYTHONPATH=. python3 <この場所> ../data <trial の data>"""
import sys
import numpy as np, pandas as pd
import kanto_profile_events as Q
from kanto_profile_runs import flags
from kanto_profile_eval import truth, hit, events
D, TD = sys.argv[1:3]; f = flags(D); T = truth(D); R = pd.read_csv(f'{D}/profile_runs.csv.gz', parse_dates=['t']); m = Q.missing(D)
out = (f.index >= Q.GAP[0]) & (f.index <= Q.GAP[1]); on = {k: np.asarray(f.index.isin(R.iloc[Q.front_lines(D, k)[3]].t)) & ~out for k in Q.LINE}
common = ((f.kum >= 1) | f.kum.isna()) & ~(f.sfc >= 1) & ~(f.sfcu <= -1); wind = f.sea_e >= Q.SEA_E
def fin(ok, ty, dur, share=False):
    E = events(np.asarray(ok) & on[ty], f.index, dur); E = E[~(np.array([m[a:b].mean() for a, b in zip(E.start, E.end)]) > Q.MISS_MAX)].reset_index(drop=True)
    E = E[Q.cold_types(D, f, E, ty).ctype != 2].reset_index(drop=True)
    if ty == '南': E = E[Q.sea_wind(f, E) >= Q.SEA_SHARE]
    if share: E = E[np.array([wind[a:b].mean() for a, b in zip(E.start, E.end)]) >= .5]
    return E.reset_index(drop=True)
S = fin(Q.shape_ok(f, '南'), '南', 6); J = pd.read_csv(f'{TD}/event_exclusions.csv', parse_dates=['start', 'end']); K = J[J.excluded.isna()]
ov = lambda E, a, b: bool(((E.start <= b) & (E.end >= a)).any()); C = T['CAD85']; g = {k: v for k, v in T.items() if k != '今の180'}
O, N = [], {}
for n, share in (('毎時', False), ('半分以上', True)):
    for d in (6, 5, 4, 3):
        e = fin(common if share else Q.shape_ok(f, '東'), '東', d, share); E = Q.union({'南': S, '東': e}); new = E[[not ov(J, a, b) for a, b in zip(E.start, E.end)]]; N[n, d] = new
        O.append({'銚子の風': n, '時間': d, '事例': len(E), '東': len(e), **{k: f'{hit(E, v)}/{len(v)}' for k, v in g.items()}, '東だけのCAD85': hit(e, C), '新しい': len(new), '新しいうちCAD85と重なる': sum(ov(C, a, b) for a, b in zip(new.start, new.end)), '249': ov(E, pd.Timestamp('2024-01-21 07'), pd.Timestamp('2024-01-21 14')), '77': ov(E, pd.Timestamp('2013-03-10 06'), pd.Timestamp('2013-03-10 16'))})
pd.options.display.width = 260; pd.options.display.max_columns = 40; print(pd.DataFrame(O).to_string(index=False))
# 論文の CAD 85 のうち東の型にならないものは、何時間続いたか(どの条件で切れるか)
r = []
for a, b in zip(C.start, C.end):
    s = pd.Series(np.asarray(Q.shape_ok(f, '東')) & on['東'], f.index)[a:b]; w = wind[a:b]; l = pd.Series(on['東'], f.index)[a:b]; k = common[a:b]
    run = lambda x: int(x.groupby((~x).cumsum()).sum().max()) if len(x) else 0
    r.append((len(s), run(s), run(w), run(l), run(k)))
r = pd.DataFrame(r, columns=['CADの長さ', '全部', '銚子の風', '線', '熊谷']); print('論文の CAD 85: 続いた時間(途切れなし)の中央値'); print(r.median().to_dict()); print('6時間以上の数', (r >= 6).sum().to_dict(), ' 3時間以上', (r >= 3).sum().to_dict()); print('全部の続いた時間', r['全部'].value_counts().sort_index().to_dict())
for d in (5, 4, 3): print(d, [(str(a)[:13], int((b - a) / pd.Timedelta('1h') + 1), 'CAD' if ov(C, a, b) else '') for a, b in zip(N['毎時', d].start, N['毎時', d].end)])
q = N['半分以上', 6]; print('銚子の風を半分以上・6時間で新しく入る事例'); print([(str(a)[:13], str(b)[5:13], int((b - a) / pd.Timedelta('1h') + 1), f'銚子{wind[a:b].mean():.0%}', 'CAD' if ov(C, a, b) else '', ';'.join(f"{x.event}" for x in J[(J.start <= b) & (J.end >= a)].itertuples())) for a, b in zip(q.start, q.end)])
X = pd.read_csv('/tmp/claude-0/s/873428040939/scratchpad/min/excl_216.csv', parse_dates=['start', 'end']) if len(sys.argv) > 3 else None
if X is not None: print('前の216にあったもの', [int(x.event) for x in X[X.excluded.isna()].itertuples() if ov(q, x.start, x.end)])
