"""しきい値(温度傾度の上位5%、前線ラインの長さ50 km、風の差2 m/s)の根拠を示す図のための集計(16冬、12〜2月)。

1回の計算で次を保存する(thresholds_raw.npz)。図はこのファイルから kanto_grid_thresholds_plot.py で描く。
  - 温度傾度 G の度数分布: 時刻(0〜23時)ごと、0.5 ℃/100 km 刻み。分母は「時刻 × 使える格子点」
  - 候補の前線ライン: TFP=0 の線のうち G がしきい値(上位10%・5%・3% = 18.3・22.6・25.6)以上で 30 km 以上続く部分。
    1本ごとに 時刻、しきい値、長さ、平均の傾き、風の差 dv を記録する(長さ・風の差の条件は後から当てはめる)
使い方: python3 kanto_grid_thresholds.py <hourly.pkl> <stations.csv> <出力フォルダ(data)>
"""
import sys, pickle
import numpy as np, pandas as pd
from multiprocessing import Pool
import kanto_grid as K
from kanto_common import load_stations

THRS = (18.3, 22.6, 25.6); BINS = np.arange(0, 150.5, 0.5)


def one_winter(y):
    names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
    lo, hi = f'{y}-12-01 01:00', f'{y+1}-03-01 00:00'
    T = pd.DataFrame({n: A[n].temp for n in names}).loc[lo:hi]
    ws = pd.DataFrame({n: A[n].ws for n in names}).loc[lo:hi]; wd = pd.DataFrame({n: A[n].wd for n in names}).loc[lo:hi]
    Vs = -ws * np.cos(np.radians(wd)); Vs[ws == 0] = 0.0
    hist = np.zeros((24, len(BINS) - 1), np.int64); rows = []
    for t in T.index:
        if t.month not in (12, 1, 2): continue
        F = K.interp(xy, T.loc[t].values, mask); G, TFP, nx, ny = K.gradients(F)
        g = G[mask]; g = g[np.isfinite(g)]
        if len(g) == 0: continue
        hist[t.hour] += np.histogram(np.clip(g, 0, BINS[-1] - 1e-6), BINS)[0]
        V = K.interp(xy, Vs.loc[t].values, mask)
        for thr in THRS:
            for r in K.front_runs(G, TFP, nx, ny, V, thr, 30.0):
                rows.append((t.value, thr, r['len_km'], r['G_mean'], r['dv']))
    return hist, np.array(rows, float).reshape(-1, 5)


if __name__ == '__main__':
    A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); O = sys.argv[3]
    res = []
    with Pool(4) as p:
        for r in p.imap_unordered(one_winter, range(2009, 2025)):
            res.append(r); print(f'完了 {len(res)}/16 冬', flush=True)
    hist = sum(r[0] for r in res); runs = np.concatenate([r[1] for r in res])
    np.savez_compressed(f'{O}/thresholds_raw.npz', hist=hist, bins=BINS, runs=runs, thrs=np.array(THRS))
    print('格子点×時刻の数', hist.sum(), ' 候補のライン', len(runs))
