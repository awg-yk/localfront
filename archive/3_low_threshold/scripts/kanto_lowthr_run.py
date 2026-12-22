"""温度傾度のしきい値を下げた格子法の計算(16冬、11〜3月)。夜間冷却を除く条件を比べるため、暖かい側・冷たい側の風も記録する。

しきい値: 上位40%・30%・20%・15%・10%(nm_grad_hist.npz の11〜3月の分布から。8.3・10.3・13.0・14.9・17.4 ℃/100 km)。
  藤部(1990)の「隣の観測点との差 3 ℃」は、銚子〜香取(35 km)で 8.7 ℃/100 km にあたり、上位40%に近い。
各時刻・各しきい値で、TFP=0 の線のうち G がしきい値以上で 30 km 以上続く部分を求め、
  t, k(しきい値の番号), 長さ, 平均の G, dv, de, 平均の緯度・経度, 暖かい側・冷たい側の平均の風(wu, wv, cu, cv)を記録する。
  wu, cu は西風成分 u(東風成分は −u)、wv, cv は南風成分。長さ・風・継続時間の条件は後から当てはめる。
出力: <data>/nm_runs_low.npz
使い方: python3 kanto_lowthr_run.py <hourly.pkl> <stations.csv> <data>
"""
import sys, pickle
import numpy as np, pandas as pd
from multiprocessing import Pool
import kanto_grid as K
from kanto_common import load_stations

MONTHS = (11, 12, 1, 2, 3); PCTS = (40, 30, 20, 15, 10)


def pct(h, b, p):
    e = h.sum(0)[::-1].cumsum()[::-1] / h.sum() * 100
    return float(np.interp(-p, -e, b[:-1]))


def runs_winter(y):
    names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
    lo, hi = f'{y}-11-01 01:00', f'{y+1}-04-01 00:00'
    T = pd.DataFrame({n: A[n].temp for n in names}).loc[lo:hi]; T = T[T.index.month.isin(MONTHS)]
    ws = pd.DataFrame({n: A[n].ws for n in names}).loc[T.index]; wd = pd.DataFrame({n: A[n].wd for n in names}).loc[T.index]
    Vs = -ws * np.cos(np.radians(wd)); Us = -ws * np.sin(np.radians(wd)); Vs[ws == 0] = 0.0; Us[ws == 0] = 0.0
    rec = []
    for t in T.index:
        F = K.interp(xy, T.loc[t].values, mask)
        if not np.isfinite(F[mask]).any(): continue
        G, TFP, nx, ny = K.gradients(F)
        V = K.interp(xy, Vs.loc[t].values, mask); U = K.interp(xy, Us.loc[t].values, mask)
        for k, thr in enumerate(THRS):
            for r in K.front_runs(G, TFP, nx, ny, V, thr, 30.0, U):
                rec.append((t.value, k, r['len_km'], r['G_mean'], r['dv'], r['de'], r['lat'], r['lon'], r['wu'], r['wv'], r['cu'], r['cv']))
    return np.array(rec, float).reshape(-1, 12)


if __name__ == '__main__':
    A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); O = sys.argv[3]
    h = np.load(f'{O}/nm_grad_hist.npz'); THRS = tuple(round(pct(h['hist'], h['bins'], p), 1) for p in PCTS)
    print('しきい値', dict(zip(PCTS, THRS)), flush=True)
    with Pool(4) as p:
        out = []
        for r in p.imap_unordered(runs_winter, range(2009, 2025)): out.append(r); print(f'{len(out)}/16', flush=True)
    R = np.concatenate(out)
    np.savez_compressed(f'{O}/nm_runs_low.npz', **{c: R[:, i].astype('int64' if c == 't' else 'int8' if c == 'k' else 'float32') for i, c in enumerate(
        ['t', 'k', 'len', 'G', 'dv', 'de', 'lat', 'lon', 'wu', 'wv', 'cu', 'cv'])}, thrs=np.array(THRS), pcts=np.array(PCTS))
    print('候補ライン', len(R))
