"""試し(2026-12-23 ユーザーの質問): 風の条件を「暖気側 − 寒気側の差」ではなく「暖気側の風だけ」にするとどうなるか。ほかの条件は今のまま。
使い方(2_kanto_front/scripts から): PYTHONPATH=. python3 <この場所> ../data <kanto_warm_only_lines.py の出力> [前の一覧 event_exclusions.csv]"""
import sys
import numpy as np, pandas as pd
import kanto_profile_events as Q
from kanto_profile_runs import flags
from kanto_profile_eval import truth, hit, events
D, WP = sys.argv[1:3]; f = flags(D); T = truth(D); W = pd.read_pickle(WP); m = Q.missing(D); C = T['CAD85']; g = {k: v for k, v in T.items() if k != '今の180'}
east = W.nx > W.ny.abs(); now = {'南': (W.dv >= 2) & (W.wv >= 0), '東': (W.de >= 2) & east}
print('寒気側の風速', W.cs.describe().round(1).to_dict()); print('暖気側の風速', W.ws.describe().round(1).to_dict())
for k, c in now.items(): x = W[c]; print(k, '型の線', len(x), '寒気側の風速 中央値', round(x.cs.median(), 1), '2未満', f'{(x.cs < 2).mean():.0%}', '暖気側', round(x.ws.median(), 1), ' 寒気側の成分の中央値', round((x.cv if k == '南' else -x.cu).median(), 1), '暖気側の成分', round((x.wv if k == '南' else -x.wu).median(), 1), ' 差のうち寒気側の逆風の分が半分以上', f'{((-x.cv if k == "南" else x.cu) >= (x.dv if k == "南" else x.de) / 2).mean():.0%}')
def run(q, n):
    r = {}
    for ty, c in q.items():
        E = events(np.asarray(Q.shape_ok(f, ty)) & np.asarray(f.index.isin(W.t[c])), f.index, 6); E = E[~(np.array([m[a:b].mean() for a, b in zip(E.start, E.end)]) > Q.MISS_MAX)].reset_index(drop=True); E = E[Q.cold_types(D, f, E, ty).ctype != 2].reset_index(drop=True); r[ty] = E[Q.sea_wind(f, E) >= Q.SEA_SHARE].reset_index(drop=True) if ty == '南' else E
    E = Q.union(r); O.append({'条件': n, '事例': len(E), '南': len(r['南']), '東': len(r['東']), **{k: f'{hit(E, v)}/{len(v)}' for k, v in g.items()}}); return E
O = []; B = run(now, '今(差 ≥ 2)'); V = {}
for a in (1, 1.5, 2, 3): V[a] = run({'南': W.wv >= a, '東': (-W.wu >= a) & east}, f'暖気側の海からの成分 ≥ {a}')
for a in (2, 3, 4): run({'南': (W.ws >= a) & (W.wv >= 0), '東': (W.ws >= a) & (W.wu <= 0) & east}, f'暖気側の風速 ≥ {a}(北寄り・西寄りでない)')
for a in (1.5, 2): run({'南': now['南'], '東': (-W.wu >= a) & east}, f'南は今のまま、東だけ暖気側の東風 ≥ {a}')
run({'南': now['南'], '東': now['東'] & (-W.wu >= W.wv.mul(-1))}, '東は差 ≥ 2 で、暖気側の東風が北風より強い'); run({'南': W.wv >= 2, '東': (-W.wu >= 2) & east & (-W.wu >= -W.wv)}, '暖気側だけ ≥ 2 で、東は東風が北風より強い')
pd.options.display.width = 260; pd.options.display.max_columns = 40; print(pd.DataFrame(O).to_string(index=False))
ov = lambda E, a, b: bool(((E.start <= b) & (E.end >= a)).any())
if len(sys.argv) > 3:
    X = pd.read_csv(sys.argv[3], parse_dates=['start', 'end']); X = X[X.excluded.isna()]
    for a, E in V.items(): print(f'暖気側 ≥ {a}: 今の215でなくなる', [int(r.event) for r in X.itertuples() if not ov(E, r.start, r.end)], ' 新しい', sum(not ov(B, a_, b_) for a_, b_ in zip(E.start, E.end)), ' 北寄りの10で残る', [n for n in (45, 67, 149, 178, 180, 196, 197, 290, 298, 300) if ov(E, *X.set_index('event').loc[n, ['start', 'end']])])
E = V[1.5]; n = E[[not ov(B, a, b) for a, b in zip(E.start, E.end)]]; print('暖気側 ≥ 1.5 で新しい', [(str(a)[:13], t, 'CAD' if ov(C, a, b) else '') for a, b, t in zip(n.start, n.end, n.ty)])
for k, c in now.items(): x, y = W[c], W[(W.wv >= 1.5) if k == '南' else (-W.wu >= 1.5) & east]; print(k, '差 ≥ 2 の線のうち暖気側 ≥ 1.5 も満たす', f'{x.index.isin(y.index).mean():.0%}', ' 逆', f'{y.index.isin(x.index).mean():.0%}')
z = W[(W.wv >= 1.5) & (W.dv < 2)]; print('南: 暖気側 ≥ 1.5 だが差 < 2 の線', len(z), '寒気側の南風成分の中央値', round(z.cv.median(), 1))
