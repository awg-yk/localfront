"""kanto_nm_run.py の候補ラインを、風のベクトルで見た量もつけて計算し直す(先生の助言③の続き)。

しきい値は nm_runs.npz(60地点)のものをそのまま使う。各時刻、南風成分 Vs と東風成分 U を格子に補間し、
各候補ラインについて kanto_grid.front_runs の dv(南風成分の差)、de(東風成分の差)、conv、vec、ang、along を記録する(意味は kanto_grid.py)。
風の条件(2026-12-21 から): dv ≥ 2 または de ≥ 2(kanto_grid.wind_ok)。
出力: <data>/nm_runs_wind.npz(nm_runs.npz と同じ形 + de, conv, vec, ang, along)と、
      <data>/nm_runs.npz を de つきで書き直したもの(線そのものは同じ。しきい値 thrs もそのまま)
使い方: python3 kanto_nm_run_wind.py <hourly.pkl> <stations.csv> <data>
"""
import sys, pickle
import numpy as np, pandas as pd
from multiprocessing import Pool
import kanto_grid as K
from kanto_common import load_stations
from kanto_grid_cells_count import cells_of, NX

MONTHS = (11, 12, 1, 2, 3)


def runs_winter(y):
    names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
    lo, hi = f'{y}-11-01 01:00', f'{y+1}-04-01 00:00'
    T = pd.DataFrame({n: A[n].temp for n in names}).loc[lo:hi]; T = T[T.index.month.isin(MONTHS)]
    ws = pd.DataFrame({n: A[n].ws for n in names}).loc[T.index]; wd = pd.DataFrame({n: A[n].wd for n in names}).loc[T.index]
    Vs = -ws * np.cos(np.radians(wd)); Us = -ws * np.sin(np.radians(wd)); Vs[ws == 0] = 0.0; Us[ws == 0] = 0.0
    rec, cells = [], []
    for t in T.index:
        F = K.interp(xy, T.loc[t].values, mask); G, TFP, nx, ny = K.gradients(F)
        V = K.interp(xy, Vs.loc[t].values, mask); U = K.interp(xy, Us.loc[t].values, mask)
        for k, thr in enumerate(THRS):
            for r in K.front_runs(G, TFP, nx, ny, V, thr, 30.0, U=U):
                c = sorted(iy * NX + ix for iy, ix in cells_of(r['xy']))
                rec.append((t.value, k, r['len_km'], r['G_mean'], r['dv'], r['lat'], r['lon'], len(c),
                            r['conv'], r['vec'], r['ang'], r['along'], r['de'])); cells.append(c)
    return np.array(rec, float).reshape(-1, 13), np.array([c for cc in cells for c in cc], np.int32)


A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); O = sys.argv[3]
THRS = tuple(np.load(f'{O}/nm_runs.npz')['thrs'])
if __name__ == '__main__':
    print('しきい値', THRS, flush=True)
    with Pool(4) as p:
        out = []
        for r in p.imap_unordered(runs_winter, range(2009, 2025)): out.append(r); print(f'ライン {len(out)}/16', flush=True)
    R = np.concatenate([o[0] for o in out]); C = np.concatenate([o[1] for o in out])
    o = np.argsort(R[:, 0], kind='stable'); off = np.r_[0, np.cumsum(R[:, 7].astype(int))]          # 時刻の順に並べ直す
    R = R[o]; C = np.concatenate([C[off[i]:off[i + 1]] for i in o])
    base = dict(t=R[:, 0].astype('int64'), k=R[:, 1].astype(int), len=R[:, 2], G=R[:, 3], dv=R[:, 4], de=R[:, 12],
                lat=R[:, 5], lon=R[:, 6], ncell=R[:, 7].astype(int), cells=C, thrs=np.array(THRS))
    np.savez_compressed(f'{O}/nm_runs_wind.npz', conv=R[:, 8], vec=R[:, 9], ang=R[:, 10], along=R[:, 11], **base)
    np.savez_compressed(f'{O}/nm_runs.npz', **base)
    print('候補ライン', len(R))
