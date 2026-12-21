"""検出に使う格子と同じ0.05°セル(約4.5 km × 5.6 km)で、前線通過の事例数・時間数を12か月×4時間帯に分けて数える。

検出と集計の格子をそろえて、説明を1つにするため0.05°とする(2026-12、ユーザーの判断)。
注意: 観測点の2列の間の空白帯(北緯約35.79〜35.86°)に前線ラインが集まり、地図の北緯35.8°付近に東西の直線が出る。
      空白帯の中の位置は観測からは分からないため(NOTES.md 参照)。
検出条件は kanto_grid_detect の既定(冬の上位5%の温度傾度など)を全月に当てはめる。対象: 2010〜2025年。
セル: 検出の格子点(経度139.0〜141.0°、緯度34.9〜37.2°、0.05°間隔)を中心とするセル。
  ラインを2 km刻みの点にし、各点が入るセルにそのラインが通ったと数える。
  - 時間数: その時刻にラインが通ったセルに+1
  - 事例数: 事例(前線ありが MIN_H = 6時間以上、1時間の途切れ可。2026-12-21 に3時間から6時間へ変更、明瞭な前線の条件に統一)の間に一度でも通ったセルに+1。事例の開始時刻の月・時間帯で分類。
出力: grid_cell_count.npz(ev [12,4,NY,NX]、hours [12,4,NY,NX]、n_ev [12,4]、lat、lon(セル中心))
使い方: python3 kanto_grid_cells_count.py <hourly.pkl> <stations.csv> <出力フォルダ>
"""
import sys, pickle
import numpy as np, pandas as pd
from multiprocessing import Pool
import kanto_grid as K, kanto_grid_detect as D
from kanto_grid_cells import event_spans
from kanto_grid_cells_split import band_of
from kanto_common import load_stations

MIN_H = 6   # 事例とみなす継続時間(時間)
STEP = 0.05; CLON = K.LON; CLAT = K.LAT; LON0, LAT0 = CLON[0], CLAT[0]; NX, NY = len(CLON), len(CLAT)


def cells_of(xy):
    if len(xy) < 2: return set()
    seg = np.hypot(*np.diff(xy, axis=0).T); s = np.r_[0, np.cumsum(seg)]; q = np.arange(0, s[-1] + 1e-9, 2.0)
    lon = np.interp(q, s, xy[:, 0]) / K.KX + 140; lat = np.interp(q, s, xy[:, 1]) / K.KY + 36
    ix = np.rint((lon - LON0) / STEP).astype(int); iy = np.rint((lat - LAT0) / STEP).astype(int)   # 最も近い格子点のセル
    ok = (ix >= 0) & (ix < NX) & (iy >= 0) & (iy < NY)
    return set(zip(iy[ok], ix[ok]))


def one_year(y):
    names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
    lo, hi = f'{y}-01-01 01:00', f'{y+1}-01-01 00:00'
    T = pd.DataFrame({n: A[n].temp for n in names}).loc[lo:hi]
    ws = pd.DataFrame({n: A[n].ws for n in names}).loc[lo:hi]; wd = pd.DataFrame({n: A[n].wd for n in names}).loc[lo:hi]
    Vs = -ws * np.cos(np.radians(wd)); Vs[ws == 0] = 0.0
    Us = -ws * np.sin(np.radians(wd)); Us[ws == 0] = 0.0       # 西風成分 u(東風成分の差 de に使う)
    hr = np.zeros((12, 4, NY, NX), int); ev = np.zeros((12, 4, NY, NX), int); n = np.zeros((12, 4), int); per_hour = {}; flag = {}
    for t in T.index:
        F = K.interp(xy, T.loc[t].values, mask); G, TFP, nx, ny = K.gradients(F); V = K.interp(xy, Vs.loc[t].values, mask); U = K.interp(xy, Us.loc[t].values, mask)
        runs = [r for r in K.front_runs(G, TFP, nx, ny, V, D.G_THR, D.L_MIN, U=U) if K.wind_ok(r)]
        flag[t] = bool(runs)
        if runs:
            c = set()
            for r in runs: c |= cells_of(r['xy'])
            per_hour[t] = c
            for (i, j) in c: hr[t.month - 1, band_of(t.hour), i, j] += 1
    for (s, e) in event_spans(pd.Series(flag), MIN_H):
        c = set()
        for t in pd.date_range(s, e, freq='h'): c |= per_hour.get(t, set())
        m, b = s.month - 1, band_of(s.hour); n[m, b] += 1
        for (i, j) in c: ev[m, b, i, j] += 1
    return hr, ev, n


if __name__ == '__main__':
    A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); O = sys.argv[3]
    res = []
    with Pool(4) as p:
        for r in p.imap_unordered(one_year, range(2010, 2026)):
            res.append(r); print(f'完了 {len(res)}/16 年', flush=True)
    hr, ev, n = [sum(r[k] for r in res) for k in range(3)]
    np.savez(f'{O}/grid_cell_count.npz', hours=hr, ev=ev, n_ev=n, lat=CLAT, lon=CLON)
    print('月別の事例数', n.sum(1))
