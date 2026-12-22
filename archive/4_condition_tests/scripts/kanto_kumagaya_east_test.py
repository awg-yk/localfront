"""試し(2026-12-22、採用前): 「熊谷の地上が東風でない」を条件に加えた場合の比べ。
使い方(2_kanto_front/scripts から): PYTHONPATH=. python3 ../../archive/4_condition_tests/scripts/kanto_kumagaya_east_test.py ../data"""
import sys
import pandas as pd, numpy as np
from kanto_profile_events import *
D = sys.argv[1]; f = flags(D); T = truth(D); P = pd.read_csv(D + '/profile_hourly.csv.gz', index_col=0, parse_dates=True); u = P.sfc_u; t = front_lines(D)[0]
L = f.index.isin(pd.to_datetime(t)); out = (f.index >= GAP[0]) & (f.index <= GAP[1]); m = missing(D); inn = lambda q: q[~((q.start >= GAP[0]) & (q.start <= GAP[1]))]
X = pd.read_csv(D + '/event_exclusions.csv', parse_dates=['start', 'end']); J = pd.read_csv(D + '/events_judged_new.csv').set_index('event').label
def make(c, mean=None):
    E = events(shape_ok(f).values & L & ~out & np.asarray(c), f.index, 6); E['miss'] = [m[a:b].mean() for a, b in zip(E.start, E.end)]; E = E[~(E.miss > MISS_MAX)]
    return E if mean is None else E[[not u[a:b].mean() < mean for a, b in zip(E.start, E.end)]]
for name, a in (('今', (True,)), ('毎時 東風 < 1 m/s', (~(u <= -1),)), ('毎時 東風 < 2 m/s', (~(u <= -2),)), ('事例平均の東風 ≤ 0.5 m/s', (True, -.5)), ('事例平均の東風 ≤ 0.3 m/s', (True, -.3)), ('事例平均の東風 ≤ 1 m/s', (True, -1))):
    E = make(*a); lost = [r.event for r in X.itertuples() if not ((E.start <= r.end) & (E.end >= r.start)).any()]
    print(name, len(E), {k: f'{hit(E, inn(v))}/{len(inn(v))}' for k, v in T.items()}); print('   なくなる番号', lost, ' うち判定済み', {i: J[i][:12] for i in lost if i in J.index})
