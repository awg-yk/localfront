"""kanto_contour_front.py の線から事例を作り、今の事例・判定済みの事例と比べる(試し)。線のほかの条件(上空・熊谷・海岸の風・抜け・6時間・総観規模の前線型)は今と同じ。
使い方: PYTHONPATH=. python3 kanto_contour_front_events.py <data> <data/trial> <線の csv.gz>"""
import sys
import numpy as np, pandas as pd
import kanto_profile_events as P
from kanto_profile_runs import flags
from kanto_profile_eval import truth, hit, events
D = sys.argv[1]; f = flags(D); T = truth(D); R = pd.read_csv(sys.argv[3], parse_dates=['t']); X = pd.read_csv(f'{sys.argv[2]}/event_exclusions.csv', parse_dates=['start', 'end']); now = X[X.excluded.isna()]; ex = X[X.excluded.notna()]
out = (f.index >= P.GAP[0]) & (f.index <= P.GAP[1]); m = P.missing(D)
def build(lev, pct, lmin):
    q = {}
    for ty in '南東':
        r = R[(R.ty == ty) & (R.lev == lev) & (R.pct == pct) & (R.len >= lmin) & (R.boso <= .5)]
        if ty == '東': r = r[r.nx > r.ny.abs()]
        E = events(P.shape_ok(f, ty).values & f.index.isin(r.t) & ~out, f.index, P.DUR); E = E[~(np.array([m[a:b].mean() for a, b in zip(E.start, E.end)]) > P.MISS_MAX)].reset_index(drop=True)
        E = E[P.cold_types(D, f, E, ty).ctype != 2].reset_index(drop=True); q[ty] = E[P.sea_wind(f, E) >= P.SEA_SHARE].reset_index(drop=True) if ty == '南' else E
    return P.union(q)
if __name__ == '__main__':
    print('今の一覧', len(now), {k: f'{hit(now, v)}/{len(v)}' for k, v in T.items() if '日' not in k})
    for lev, pct, lmin in [(1.5, 20, 50), (1., 20, 50), (.5, 20, 50), (2., 20, 50), (1.5, 30, 50), (1., 30, 50), (1.5, 40, 50), (1.5, 20, 30), (1., 20, 30), (1.5, 30, 30)]:
        E = build(lev, pct, lmin); new = E[~np.array([((now.start <= b) & (now.end >= a)).any() for a, b in zip(E.start, E.end)])]; lost = now[~np.array([((E.start <= b) & (E.end >= a)).any() for a, b in zip(now.start, now.end)])]
        print(f'{lev} m/s 上位{pct}% {lmin}km: {len(E)}事例', E.ty.value_counts().to_dict(), '今と重なる', len(now) - len(lost), '加わる', len(new), '(うち判定で外した事例と重なる', hit(ex, new) if 0 else sum(bool(((ex.start <= b) & (ex.end >= a)).any()) for a, b in zip(new.start, new.end)), ')', {k: hit(E, T[k]) for k in ('局地20', '違う10', '総観15', 'CADよい5', 'CAD85')}, '確認済みで外れる', lost[lost.label.notna()].event.tolist())
