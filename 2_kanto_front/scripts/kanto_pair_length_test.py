"""②(気温差)に長さの条件を移したらどうなるかの試し(2027-01-01、ユーザーの案: ①②だけで事例を選び、③の線は引くための道具にする)。
② の形: 隣どうしの2地点(ドロネー、40 km 以内、10 km より近い組は ℃/10 km)で 5 ℃以上の組が、三角形をとおして隣どうしでつながり、組の中点の一番離れた2つの間が L km 以上。
風つき: 組の暖かい側の地点の風が海から(南風か東風の成分が1 m/s以上)で、冷たい側は同じ成分が1 m/s未満の組だけを使う(今の③の風の境目を、地点の風で見る形)。
①と②が同時に6時間以上(1時間の途切れは可)続くものを事例とし、今の事例(①〜③)と比べる。
使い方: python3 kanto_pair_length_test.py <hourly.pkl> <地点.csv> <data> <出力.pkl>"""
import sys, pickle
HP, SPT, D, OUT = sys.argv[1:5]; sys.argv = ['x', '', '', '', '', 'D']
import numpy as np, pandas as pd
from scipy.spatial import Delaunay
from multiprocessing import Pool
import kanto_grid as K, kanto_profile_runs as PR, kanto_profile_events as PE
from kanto_profile_eval import events
from kanto_common import load_stations
f = PR.flags(D); I = f.index; w = (f.sea_cho | f.sea_tat).values; P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = np.asarray(K.station_xy(S, N), float)
g = lambda k: np.array([P[n][k][~P[n].index.duplicated()].reindex(I).values for n in N], float).T
T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); V, U = -ws * np.cos(wd), -ws * np.sin(wd); del P
TR = Delaunay(xy).simplices; ED = sorted({tuple(sorted((t[a], t[b]))) for t in TR for a, b in ((0, 1), (1, 2), (0, 2))}); ED = [e for e in ED if np.hypot(*(xy[e[0]] - xy[e[1]])) <= 40]; ID = {e: i for i, e in enumerate(ED)}
A, B = np.array(ED).T; DS = np.hypot(*(xy[A] - xy[B]).T); MID = (xy[A] + xy[B]) / 2
LK = [(ID[p], ID[q]) for t in TR for s in [[tuple(sorted((t[a], t[b]))) for a, b in ((0, 1), (1, 2), (0, 2))]] for x in range(3) for y in range(x) for p, q in [(s[x], s[y])] if p in ID and q in ID]


def longest(on):
    """on の組のつながりのうち、中点の一番離れた2つの間の最大(km)。組がなければ nan、1組だけなら 0"""
    k = np.flatnonzero(on)
    if not len(k): return np.nan
    p = {i: i for i in k}
    def r(i):
        while p[i] != i: i = p[i]
        return i
    for a, b in LK:
        if on[a] and on[b]: p[r(a)] = r(b)
    c = {}
    for i in k: c.setdefault(r(i), []).append(i)
    return max(np.hypot(*(MID[q][:, None] - MID[q][None]).transpose(2, 0, 1)).max() for q in c.values())


def one(i):
    d = T[i][A] - T[i][B]; v = (np.abs(d) / np.minimum(DS, 10) * 10).round(3); on = np.nan_to_num(v) >= 5
    if not on.any(): return np.nan, np.nan, 0
    h, c = np.where(d > 0, A, B), np.where(d > 0, B, A); z = lambda X, s: (s * X[i][h] >= 1) & (s * X[i][c] < 1)
    return longest(on), longest(on & (z(V, 1) | z(U, -1))), int(on.sum())


if __name__ == '__main__':
    k = np.flatnonzero(w)
    with Pool(4) as p: o = p.map(one, k, chunksize=200)
    R = pd.DataFrame(np.nan, index=I, columns=['L', 'LW', 'n']); R.iloc[k] = np.array(o, float); R.to_pickle(OUT)
    base = PE.detect(PE.satisfied(D, f)); X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); J = X[X.excluded.isna() & (X.event < 900)]; C = J[J.label.notna()]; M = X[X.excluded.notna()]
    PC = pd.read_csv(f'{D}/paper_now.csv') if False else None; ln = pd.read_csv(f'{D}/profile_runs.csv.gz', parse_dates=['t']).t.unique(); has = pd.Series(I.isin(ln), I)
    hit = lambda E, G: int(sum(((G.start <= b) & (G.end >= a)).any() for a, b in zip(E.start, E.end))); print('組', len(ED), ' ①の時刻', w.sum(), ' 今の①〜③', len(base), ' 残した', len(J), ' 確認済み', len(C)); r = []
    for nm, c in (('気温だけ', R.L), ('風つき', R.LW)):
        for L in (-1, 20, 30, 40, 50, 60, 80, 100):
            on = w & (c >= L).values; E = events(on, I, 6); h = [has[a:b].mean() for a, b in zip(E.start, E.end)]
            r.append(dict(案=nm, 長さ='なし' if L < 0 else L, 時刻=int(on.sum()), 事例=len(E), 残した294=hit(J, E), 確認済み=hit(C, E), 今の355=hit(base, E), 新しい=len(E) - hit(E, base), 外した=hit(M, E), 線が半分以上ある=int((np.array(h) >= .5).sum()), 時間中央=((E.end - E.start) / pd.Timedelta('1h') + 1).median()))
    print(pd.DataFrame(r).to_string(index=False))
