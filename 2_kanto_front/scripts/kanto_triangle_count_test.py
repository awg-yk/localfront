"""②を「5 ℃以上の辺をもつドロネー三角形が2つ以上」と言いかえられるかの確かめ(2027-01-01、ユーザーの質問)。辺 = 5 ℃以上で、暖かい側だけに海からの風がある組。
使い方: python3 kanto_triangle_count_test.py <hourly.pkl> <地点.csv> <kanto_pair_wind_select.py の出力.pkl> <data>"""
import sys, pickle
import numpy as np, pandas as pd
from scipy.spatial import Delaunay
import kanto_grid as K, kanto_profile_runs as PR, kanto_profile_events as PE
from kanto_profile_eval import events
from kanto_common import load_stations
P = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); N = [n for n in S if n in P]; del P; TR = [[N[i] for i in t] for t in Delaunay(np.asarray(K.station_xy(S, N), float)).simplices]
_, L, PP, _ = pickle.load(open(sys.argv[3], 'rb')); D = sys.argv[4]; I = PR.flags(D).index; X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); J = X[X.excluded.isna() & (X.event < 900)]; C = J[J.label.notna()]; ED = {}
for k, t in enumerate(TR): [ED.setdefault(frozenset((t[a], t[b])), []).append(k) for a, b in ((0, 1), (1, 2), (0, 2))]
def n(q): c = np.bincount([k for p in q for k in ED[frozenset(p)]], minlength=len(TR)); return (c >= 1).sum(), (c >= 2).sum()
L[['t1', 't2']] = [n(q) for q in PP]; L['ind'] = [any(not set(a) & set(b) for i, a in enumerate(q) for b in q[:i]) for q in PP]; on = L[L.on]; ov = lambda a, b, G: bool(((G.start <= b) & (G.end >= a)).any())
print('1組だけの時刻', (on.nw == 1).sum(), ' うち三角形が2つ以上', (on.t1[on.nw == 1] >= 2).sum())
for nm, m in (('地点の重ならない2組', L.ind), ('5℃以上の辺をもつ三角形が2つ以上', L.t1 >= 2), ('3つ以上', L.t1 >= 3), ('4つ以上', L.t1 >= 4), ('5℃以上の辺を2つもつ三角形が1つ以上', L.t2 >= 1), ('2つ以上', L.t2 >= 2)):
    E = events((L.on & m).reindex(I, fill_value=False).values, I, 6); print(nm, '事例', len(E), ' 294', sum(ov(a, b, E) for a, b in zip(J.start, J.end)), ' 確認57', sum(ov(a, b, E) for a, b in zip(C.start, C.end)), ' 地点の重ならない2組がない時刻', int((L.on & m & ~L.ind).sum()))
