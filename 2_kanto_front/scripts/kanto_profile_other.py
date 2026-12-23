"""採用した局地前線の条件(kanto_profile_events.py と同じ)を、4〜10月(2010〜2025年の16年)にそのまま当てはめて事例を数える(月ごとの比較用)。
温度傾度のしきい値も11〜3月の上位20%(13.0 ℃/100 km)のまま。天気図での確認はしていない(総観規模の前線は外していない)。
出力: <data>/events_other.csv(start, end, hours, miss)   使い方: python3 kanto_profile_other.py <hourly.pkl> <stations.csv> <data>
"""
import sys, glob, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd
import kanto_grid as K
from kanto_common import load_stations
from kanto_profile_hourly import table, coast
from kanto_profile_runs import flags_of, threshold
from kanto_profile_events import missing_of, shape_ok, sea_wind, union, is_boso, LINE, MISS_MAX, SEA_SHARE
from kanto_profile_eval import events
MONTHS = [4, 5, 6, 7, 8, 9, 10]


def one(i):
    F = K.interp(xy, T[i], mask); G, TFP, nx, ny = K.gradients(F); Z = np.zeros_like(F)
    if not any(r['len_km'] >= 50 for r in K.front_runs(G, TFP, nx, ny, Z, THR, 50, U=Z)): return []
    V = K.interp(xy, Vs[i], mask); U = K.interp(xy, Us[i], mask)
    rs = [r for r in K.front_runs(G, TFP, nx, ny, V, THR, 50, U=U) if not is_boso(r['xy'])]; return [k for k in LINE if any(LINE[k](r) for r in rs)]


if __name__ == '__main__':
    HP, SPT, D = sys.argv[1:4]; A = pickle.load(open(HP, 'rb')); S = load_stations(SPT); idx = pd.date_range('2010-04-01', '2025-10-31 23:00', freq='h'); idx = idx[idx.month.isin(MONTHS)]
    P = table(A['熊谷'], sorted(glob.glob(f'{D}/windprofiler/wp_20[12]*.csv.gz')), idx).join(coast(A, idx)); f = flags_of(P); ok = {k: shape_ok(f, k) for k in LINE}; H = idx[(ok['南'] | ok['東']).values]; print('風の形を満たす時刻', len(H), '/', len(idx), flush=True)
    N = [n for n in S if n in A]; xy = K.station_xy(S, N); mask = K.make_mask(xy); g = lambda k: np.array([A[n][k][~A[n].index.duplicated()].reindex(H).values for n in N]).T; T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); Vs, Us = np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd)); del A; THR = threshold(D)
    on = [None] * len(H)
    with Pool(4) as p:
        for i, r in enumerate(p.imap(one, range(len(H)), chunksize=32)):
            on[i] = r
            if i % 5000 == 0: print(i, flush=True)
    m = missing_of(P); q = {}
    for k in LINE:
        E = events(ok[k].values & idx.isin(H[[k in x for x in on]]), idx, 6); ms = np.array([m[a:b].mean() for a, b in zip(E.start, E.end)]); E = E[ms <= MISS_MAX].reset_index(drop=True); q[k] = E if k == '東' else E[sea_wind(f, E) >= SEA_SHARE]
    E = union(q); E['hours'] = ((E.end - E.start) / pd.Timedelta('1h') + 1).astype(int); E['miss'] = [round(m[a:b].mean(), 2) for a, b in zip(E.start, E.end)]
    E.to_csv(f'{D}/events_other.csv', index=False); print(len(E), E.ty.value_counts().to_dict(), E.start.dt.month.value_counts().sort_index().to_dict())
