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
from kanto_profile_events import missing_of, shape_ok, sea_wind, is_boso, MISS_MAX, SEA_SHARE
from kanto_profile_eval import events
MONTHS = [4, 5, 6, 7, 8, 9, 10]


def one(i):
    F = K.interp(xy, T[i], mask); G, TFP, nx, ny = K.gradients(F); Z = np.zeros_like(F)
    if not any(r['len_km'] >= 50 for r in K.front_runs(G, TFP, nx, ny, Z, THR, 50, U=Z)): return False
    V = K.interp(xy, Vs[i], mask); U = K.interp(xy, Us[i], mask)
    return any(K.wind_ok(r) and not is_boso(r['xy']) for r in K.front_runs(G, TFP, nx, ny, V, THR, 50, U=U))


if __name__ == '__main__':
    HP, SPT, D = sys.argv[1:4]; A = pickle.load(open(HP, 'rb')); S = load_stations(SPT); idx = pd.date_range('2010-04-01', '2025-10-31 23:00', freq='h'); idx = idx[idx.month.isin(MONTHS)]
    P = table(A['熊谷'], sorted(glob.glob(f'{D}/windprofiler/wp_20[12]*.csv.gz')), idx).join(coast(A, idx)); f = flags_of(P); ok = shape_ok(f); H = idx[ok.values]; print('風の形を満たす時刻', len(H), '/', len(idx), flush=True)
    N = [n for n in S if n in A]; xy = K.station_xy(S, N); mask = K.make_mask(xy); g = lambda k: np.array([A[n][k][~A[n].index.duplicated()].reindex(H).values for n in N]).T; T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); Vs, Us = np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd)); del A; THR = threshold(D)
    on = np.zeros(len(H), bool)
    with Pool(4) as p:
        for i, r in enumerate(p.imap(one, range(len(H)), chunksize=32)):
            on[i] = r
            if i % 5000 == 0: print(i, flush=True)
    E = events(pd.Series(idx.isin(H[on])).values, idx, 6); m = missing_of(P); E['hours'] = ((E.end - E.start) / pd.Timedelta('1h') + 1).astype(int); E['miss'] = [round(m[a:b].mean(), 2) for a, b in zip(E.start, E.end)]
    print('抜けの条件の前', len(E)); E = E[~(E.miss > MISS_MAX) & ~E.miss.isna() & (sea_wind(f, E) >= SEA_SHARE)]; E.to_csv(f'{D}/events_other.csv', index=False); print(len(E), E.start.dt.month.value_counts().sort_index().to_dict())
