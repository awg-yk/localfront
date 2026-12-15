"""11〜3月に期間を広げた格子法の計算(2009/10〜2024/25 の16冬)。2段階で行う。
  1) 温度傾度 G の分布(時刻別、0.1 ℃/100 km 刻み)を 11〜3月の全時刻・全格子で求め、上位10%・5%・3% の値をしきい値にする。
  2) 各時刻について、3つのしきい値それぞれで TFP=0 の線のうち G がしきい値以上で 30 km 以上続く部分(候補ライン)を求め、
     長さ・平均の傾き・風の差 dv・平均の緯度経度・通ったセル(0.05°格子)を記録する。長さ・風の差・継続時間の条件は後から当てはめる。
出力: nm_grad_hist.npz(hist[24, nbins], bins)、nm_runs.npz(各ラインの t, k(しきい値の番号), len, G, dv, lat, lon, cells, off)
使い方: python3 kanto_nm_run.py <hourly.pkl> <stations.csv> <出力フォルダ(data)>
"""
import sys, pickle
import numpy as np, pandas as pd
from multiprocessing import Pool
import kanto_grid as K
from kanto_common import load_stations
from kanto_grid_cells_count import cells_of, NX

MONTHS = (11, 12, 1, 2, 3); BINS = np.arange(0, 200.01, 0.1)


def fields(y, with_v):
    names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
    lo, hi = f'{y}-11-01 01:00', f'{y+1}-04-01 00:00'
    T = pd.DataFrame({n: A[n].temp for n in names}).loc[lo:hi]
    T = T[T.index.month.isin(MONTHS)]
    if with_v:
        ws = pd.DataFrame({n: A[n].ws for n in names}).loc[T.index]; wd = pd.DataFrame({n: A[n].wd for n in names}).loc[T.index]
        Vs = -ws * np.cos(np.radians(wd)); Vs[ws == 0] = 0.0
    for t in T.index:
        F = K.interp(xy, T.loc[t].values, mask); G, TFP, nx, ny = K.gradients(F)
        V = K.interp(xy, Vs.loc[t].values, mask) if with_v else None
        yield t, G, TFP, nx, ny, V


def hist_winter(y):
    h = np.zeros((24, len(BINS) - 1), np.int64)
    for t, G, *_ in fields(y, False):
        g = G[np.isfinite(G)]; h[t.hour] += np.histogram(np.clip(g, 0, BINS[-1] - 1e-6), BINS)[0]
    return h


def runs_winter(y):
    rec, cells = [], []
    for t, G, TFP, nx, ny, V in fields(y, True):
        for k, thr in enumerate(THRS):
            for r in K.front_runs(G, TFP, nx, ny, V, thr, 30.0):
                c = sorted(iy * NX + ix for iy, ix in cells_of(r['xy']))
                rec.append((t.value, k, r['len_km'], r['G_mean'], r['dv'], r['lat'], r['lon'], len(c))); cells.append(c)
    return np.array(rec, float).reshape(-1, 8), np.array([c for cc in cells for c in cc], np.int32)


def pct(h, p):
    e = h.sum(0)[::-1].cumsum()[::-1] / h.sum() * 100        # ある値以上の割合(%)
    return float(np.interp(-p, -e, BINS[:-1]))


if __name__ == '__main__':
    A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); O = sys.argv[3]
    YS = range(2009, 2025)
    with Pool(4) as p:
        hs = []
        for h in p.imap_unordered(hist_winter, YS): hs.append(h); print(f'分布 {len(hs)}/16', flush=True)
    H = sum(hs); np.savez_compressed(f'{O}/nm_grad_hist.npz', hist=H, bins=BINS)
    THRS = tuple(round(pct(H, p), 1) for p in (10, 5, 3))
    print('しきい値(上位10・5・3%)', THRS, ' 50%値', round(pct(H, 50), 1), flush=True)
    with Pool(4) as p:
        out = []
        for r in p.imap_unordered(runs_winter, YS): out.append(r); print(f'ライン {len(out)}/16', flush=True)
    R = np.concatenate([o[0] for o in out]); C = np.concatenate([o[1] for o in out])
    np.savez_compressed(f'{O}/nm_runs.npz', t=R[:, 0].astype('int64'), k=R[:, 1].astype(int), len=R[:, 2], G=R[:, 3], dv=R[:, 4],
                        lat=R[:, 5], lon=R[:, 6], ncell=R[:, 7].astype(int), cells=C, thrs=np.array(THRS))
    print('候補ライン', len(R))
