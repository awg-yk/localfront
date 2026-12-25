"""試し(2026-12-25、ユーザーの質問「数字を変えたらどうなるか」)の1: 温度傾度のしきい値(上位10・15・20・25・30・40%)と前線形成関数の下限(0.5・1・1.5・2)を変えて、前線の線を引き直す。
引く時刻は、銚子か館山の海からの風が 3 m/s 以上ある時刻とその前後1時間だけ(事例の判定に使うのはこの範囲)。
使い方(2_kanto_front/scripts で): PYTHONPATH=. python3 <このファイル> <hourly.pkl> <stations.csv> <data> <出力 csv.gz>"""
import sys, os, pickle, time
sys.path.insert(0, os.getcwd())
from multiprocessing import Pool
import numpy as np, pandas as pd
import kanto_grid as K, kanto_front_line as FL, kanto_profile_runs as PR
from kanto_common import load_stations
PCT = (10, 15, 20, 25, 30, 40); FM = (0.5, 1.5, 2.0)


def one(i):
    F = K.interp(xy, T[i], mask); V = K.interp(xy, Vs[i], mask); U = K.interp(xy, Us[i], mask); o = []
    for fm, th in [(1.0, list(range(len(PCT))))] + [(x, [PCT.index(20)]) for x in FM]:
        FL.FMIN = fm; o += [(H[i], fm, PCT[th[r['k']]], r['ty'], r['len'], r['G'], r['ff'], r['dv'], r['de'], r['lat'], r['lon'], r['nx'], r['ny']) for r in FL.lines(F, V, U, [THR[j] for j in th], 30, check=False)]
    return o


if __name__ == '__main__':
    HP, SPT, D, OUT = sys.argv[1:5]; P = pd.read_csv(f'{D}/profile_hourly.csv.gz', index_col=0, parse_dates=True); PR.SEA = 3; w = (PR.sea_wind(P, 'cho') | PR.sea_wind(P, 'tat')).values; h = P.index
    k = np.isin(h.values, np.concatenate([h[w].values + np.timedelta64(d, 'h') for d in (-1, 0, 1)])); H = h[k]; print('時刻', len(h), '→', len(H), flush=True)
    A = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in A]; xy = K.station_xy(S, N); mask = K.make_mask(xy); g = lambda c: np.array([A[n][c][~A[n].index.duplicated()].reindex(H).values for n in N]).T; T, ws, wd = g('temp'), g('ws'), np.radians(g('wd'))
    Vs, Us = np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd)); del A
    THR = [PR.threshold(D, p) for p in PCT]; print('しきい値', dict(zip(PCT, np.round(THR, 1))), flush=True); t0 = time.time()
    if len(sys.argv) > 5: one(0); t0 = time.time(); [one(i) for i in range(100, 160)]; print('1時刻', round((time.time() - t0) / 60, 3), 's → 4並列', round((time.time() - t0) / 60 * len(H) / 4 / 60, 1), '分'); sys.exit()
    R = []
    with Pool(4) as p:
        for j, r in enumerate(p.imap(one, range(len(H)), chunksize=32)):
            R += r
            if j % 5000 == 0: print(j, round(time.time() - t0), flush=True)
    pd.DataFrame(R, columns=['t', 'fm', 'pct', 'ty', 'len', 'G', 'ff', 'dv', 'de', 'lat', 'lon', 'nx', 'ny']).round(3).to_csv(OUT, index=False); print('DONE', len(R), round(time.time() - t0))
