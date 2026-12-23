"""前線形成を気温でなく温位で計算したら、前線ラインが変わるかを調べる(暫定の条件の事例の時刻から300時刻)。
温位 ≈ 気温 + 0.0098 × 標高(海面までの分。アメダス60地点は標高200 m 以下)。
使い方: PYTHONPATH=. python3 kanto_theta_test.py <hourly.pkl> <stations.csv> <data> <事例の event_exclusions.csv>"""
import sys, pickle, numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_front_line as FL
from kanto_common import load_stations
from kanto_profile_runs import threshold
A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); THR = threshold(sys.argv[3])
names = [n for n in S if n in A]; Z = np.array([S[n][2] for n in names]); XY = K.station_xy(S, names); M = K.make_mask(XY)
def one(t):
    g = lambda c: np.array([A[n][c].get(t, np.nan) for n in names]); T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); V, U = -ws * np.cos(wd), -ws * np.sin(wd); V[ws == 0] = 0; U[ws == 0] = 0
    Vg, Ug = K.interp(XY, V, M), K.interp(XY, U, M); o = []
    for q in (T, T + .0098 * Z):
        F = K.interp(XY, q, M); H = FL.frontogenesis(*(FL.smooth(a, FL.SIG) for a in (F, Vg, Ug))); o.append((H, FL.lines(F, Vg, Ug, THR)))
    (h1, l1), (h2, l2) = o; m = np.isfinite(h1) & (h1 >= FL.FMIN); d = np.nan
    if l1 and l2: d = float(np.median(cKDTree(np.vstack([r['xy'] for r in l2])).query(l1[0]['xy'])[0]))
    return bool(l1), bool(l2), d, float(np.median(np.abs(h2[m] - h1[m]))) if m.any() else np.nan, float(np.median(h1[m])) if m.any() else np.nan
if __name__ == '__main__':
    E = pd.read_csv(sys.argv[4], parse_dates=['start', 'end']); E = E[E.excluded.isna()]; H = [t for a, b in zip(E.start, E.end) for t in pd.date_range(a, b, freq='h')]
    H = [H[i] for i in np.random.default_rng(0).choice(len(H), 300, replace=False)]
    with Pool(4) as p: R = pd.DataFrame(p.map(one, H, 5), columns=['t', 'th', 'd', 'dh', 'h'])
    print('標高', Z.min(), np.median(Z), Z.max()); print('気温で線あり', R.t.sum(), '温位で線あり', R.th.sum(), '両方', (R.t & R.th).sum(), '| 線のずれ km 中央値', round(R.d.median(), 2), '90%', round(R.d.quantile(.9), 2), '10 km超', round((R.d > 10).mean(), 3), '| 前線形成の差の中央値', round(R.dh.median(), 2), '値の中央値', round(R.h.median(), 2))
