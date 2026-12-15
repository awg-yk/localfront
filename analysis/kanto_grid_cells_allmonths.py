"""12か月すべてについて、5 km格子ごとの前線通過の事例数を数える(冬以外の月は、冬の検出条件をそのまま当てはめた試行)。

検出条件は冬(12〜2月)と同じ(kanto_grid_detect の既定): 温度傾度 >= 22.6 ℃/100 km(冬の上位5%の値)、長さ >= 50 km、風の差 >= 2 m/s。
  - 注意: 夏は気温の空間差の大きさが冬と違う。しきい値は冬の分布から決めた値なので、夏の「前線」の頻度や強さの比較には使えない(目安のみ)。
  - 対象: 2010〜2025年の16暦年(59地点がそろう期間)。月別は、事例の「開始時刻」の月で分類する。
出力: grid_cell_allmonths.npz(ev_m [12,NY,NX]、hours_m [12,NY,NX]、n_ev_m [12]、n_ev_mb [12,4](月×時間帯の事例数)、hours_mh [12,24](月×時刻の前線時間))
使い方: python3 kanto_grid_cells_allmonths.py <hourly.pkl> <stations.csv> <出力フォルダ>
"""
import sys, pickle
import numpy as np, pandas as pd
from multiprocessing import Pool
import kanto_grid as K, kanto_grid_detect as D
from kanto_grid_cells import cells_of, event_spans, NY, NX
from kanto_grid_cells_split import BANDS, band_of
from kanto_front_hourly import load_stations


def one_year(y):
    names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
    lo, hi = f'{y}-01-01 01:00', f'{y+1}-01-01 00:00'
    T = pd.DataFrame({n: A[n].temp for n in names}).loc[lo:hi]
    ws = pd.DataFrame({n: A[n].ws for n in names}).loc[lo:hi]; wd = pd.DataFrame({n: A[n].wd for n in names}).loc[lo:hi]
    Vs = -ws * np.cos(np.radians(wd)); Vs[ws == 0] = 0.0
    hm = np.zeros((12, NY, NX), int); em = np.zeros((12, NY, NX), int); nm = np.zeros(12, int)
    nmb = np.zeros((12, 4), int); hmh = np.zeros((12, 24), int); per_hour = {}; flag = {}
    for t in T.index:
        F = K.interp(xy, T.loc[t].values, mask); G, TFP, nx, ny = K.gradients(F); V = K.interp(xy, Vs.loc[t].values, mask)
        runs = [r for r in K.front_runs(G, TFP, nx, ny, V, D.G_THR, D.L_MIN) if r['dv'] >= D.DV_MIN]
        flag[t] = bool(runs)
        if runs:
            c = set()
            for r in runs: c |= cells_of(r['xy'])
            per_hour[t] = c; m = t.month - 1; hmh[m, t.hour] += 1
            for (i, j) in c: hm[m, i, j] += 1
    for (s, e) in event_spans(pd.Series(flag)):
        c = set()
        for t in pd.date_range(s, e, freq='h'): c |= per_hour.get(t, set())
        m = s.month - 1; nm[m] += 1; nmb[m, band_of(s.hour)] += 1
        for (i, j) in c: em[m, i, j] += 1
    return hm, em, nm, nmb, hmh


if __name__ == '__main__':
    A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); O = sys.argv[3]
    res = []
    with Pool(4) as p:
        for r in p.imap_unordered(one_year, range(2010, 2026)):
            res.append(r); print(f'完了 {len(res)}/16 年', flush=True)
    hm, em, nm, nmb, hmh = [sum(r[k] for r in res) for k in range(5)]
    np.savez(f'{O}/grid_cell_allmonths.npz', hours_m=hm, ev_m=em, n_ev_m=nm, n_ev_mb=nmb, hours_mh=hmh, lat=K.LAT, lon=K.LON)
    print('月別の事例数(1〜12月)', nm); print('月×時間帯(0-5,6-11,12-17,18-23時)の事例数'); print(nmb)
