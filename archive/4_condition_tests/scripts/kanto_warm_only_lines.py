"""線の両側(線から15 km)の風を、風の条件をかけずに全部の線(上位20%・50 km・房総だけの線を除く)で計算する。熊谷の条件を満たす時刻だけ。
wu, wv, cu, cv = 暖気側・寒気側の平均の風(u 東向き正、v 北向き正)、ws, cs = 両側の風速の平均
使い方(2_kanto_front/scripts から): PYTHONPATH=. python3 <この場所> <hourly.pkl> <stations.csv> ../data <出力.pkl>"""
import sys, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd
import kanto_grid as K
from scipy.interpolate import RegularGridInterpolator as RG
from kanto_common import load_stations
from kanto_profile_runs import flags, threshold
from kanto_profile_events import GAP
from kanto_boso_old import is_boso
def one(i):
    F = K.interp(xy, T[i], mask); G, TF, nx, ny = K.gradients(F); V, U = K.interp(xy, Vs[i], mask), K.interp(xy, Us[i], mask); I = lambda Z: RG((K.GY[:, 0], K.GX[0]), Z, bounds_error=False, fill_value=np.nan); vi, ui, xi, yi = I(V), I(U), I(np.nan_to_num(nx)), I(np.nan_to_num(ny)); o = []
    for r in K.front_runs(G, TF, nx, ny, V, THR, 50, U=U):
        if is_boso(r['xy']): continue
        p = r['xy']; n = np.c_[xi(p[:, ::-1]), yi(p[:, ::-1])]; a, b = (p + 15 * n)[:, ::-1], (p - 15 * n)[:, ::-1]; w, c = np.c_[ui(a), vi(a)], np.c_[ui(b), vi(b)]
        o.append((H[i], r['len_km'], r['dv'], r['de'], *np.nanmean(w, 0), *np.nanmean(c, 0), np.nanmean(np.hypot(*w.T)), np.nanmean(np.hypot(*c.T)), *n.mean(0), r['lat'], r['lon']))
    return o
if __name__ == '__main__':
    HP, ST, D, OUT = sys.argv[1:5]; f = flags(D); R = pd.read_csv(f'{D}/profile_runs.csv.gz', parse_dates=['t'], usecols=['t', 'pct', 'len']); R = R[(R.pct == 20) & (R.len >= 50)]
    ok = ((f.kum >= 1) | f.kum.isna()) & ~(f.sfc >= 1) & ~(f.sfcu <= -1); H = f.index[ok & f.index.isin(R.t) & ~((f.index >= GAP[0]) & (f.index <= GAP[1]))]; print('時刻', len(H), flush=True)
    A = pickle.load(open(HP, 'rb')); S = load_stations(ST); N = [n for n in S if n in A]; xy = K.station_xy(S, N); mask = K.make_mask(xy); g = lambda k: np.array([A[n][k][~A[n].index.duplicated()].reindex(H).values for n in N]).T
    T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); Vs, Us = np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd)); del A; THR = threshold(D)
    with Pool(4) as p: L = [x for r in p.imap(one, range(len(H)), chunksize=16) for x in r]
    d = pd.DataFrame(L, columns='t len dv de wu wv cu cv ws cs nx ny lat lon'.split()); d.to_pickle(OUT); print('線', len(d)); print('DONE')
