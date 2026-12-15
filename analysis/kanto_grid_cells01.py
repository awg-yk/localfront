"""0.1°セル(約9 km × 11 km)で、前線通過の事例数・時間数を12か月×4時間帯に分けて数える。

0.05°セルでは、観測点の2列の間の空白帯(北緯約35.79〜35.86°)に前線ラインが集まり、
地図に東西の直線が出た(NOTES.md 参照)。空白帯の幅と同程度の0.1°セルにして、位置の誤差を図に反映させる。
検出条件は kanto_grid_detect の既定(冬の上位5%の温度傾度など)を全月に当てはめる。対象: 2010〜2025年。
セル: 経度139.0〜141.0°、緯度34.9〜37.2°を0.1°で区切る(セル中心 139.05, 139.15, ...)。
  ラインを2 km刻みの点にし、各点が入るセルにそのラインが通ったと数える。
  - 時間数: その時刻にラインが通ったセルに+1
  - 事例数: 事例(前線ありが3時間以上、1時間の途切れ可)の間に一度でも通ったセルに+1。事例の開始時刻の月・時間帯で分類。
出力: grid_cell01.npz(ev [12,4,NY,NX]、hours [12,4,NY,NX]、n_ev [12,4]、lat、lon(セル中心))
使い方: python3 kanto_grid_cells01.py <hourly.pkl> <stations.csv> <出力フォルダ>
"""
import sys, pickle
import numpy as np, pandas as pd
from multiprocessing import Pool
import kanto_grid as K, kanto_grid_detect as D
from kanto_grid_cells import event_spans
from kanto_grid_cells_split import band_of
from kanto_front_hourly import load_stations

STEP = 0.1; LON0, LAT0 = 139.0, 34.9
NX = int(round((141.0 - LON0) / STEP)); NY = int(round((37.2 - LAT0) / STEP))
CLON = LON0 + STEP * (np.arange(NX) + 0.5); CLAT = LAT0 + STEP * (np.arange(NY) + 0.5)


def cells_of(xy):
    if len(xy) < 2: return set()
    seg = np.hypot(*np.diff(xy, axis=0).T); s = np.r_[0, np.cumsum(seg)]; q = np.arange(0, s[-1] + 1e-9, 2.0)
    lon = np.interp(q, s, xy[:, 0]) / K.KX + 140; lat = np.interp(q, s, xy[:, 1]) / K.KY + 36
    ix = np.floor((lon - LON0) / STEP).astype(int); iy = np.floor((lat - LAT0) / STEP).astype(int)
    ok = (ix >= 0) & (ix < NX) & (iy >= 0) & (iy < NY)
    return set(zip(iy[ok], ix[ok]))


def one_year(y):
    names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
    lo, hi = f'{y}-01-01 01:00', f'{y+1}-01-01 00:00'
    T = pd.DataFrame({n: A[n].temp for n in names}).loc[lo:hi]
    ws = pd.DataFrame({n: A[n].ws for n in names}).loc[lo:hi]; wd = pd.DataFrame({n: A[n].wd for n in names}).loc[lo:hi]
    Vs = -ws * np.cos(np.radians(wd)); Vs[ws == 0] = 0.0
    hr = np.zeros((12, 4, NY, NX), int); ev = np.zeros((12, 4, NY, NX), int); n = np.zeros((12, 4), int); per_hour = {}; flag = {}
    for t in T.index:
        F = K.interp(xy, T.loc[t].values, mask); G, TFP, nx, ny = K.gradients(F); V = K.interp(xy, Vs.loc[t].values, mask)
        runs = [r for r in K.front_runs(G, TFP, nx, ny, V, D.G_THR, D.L_MIN) if r['dv'] >= D.DV_MIN]
        flag[t] = bool(runs)
        if runs:
            c = set()
            for r in runs: c |= cells_of(r['xy'])
            per_hour[t] = c
            for (i, j) in c: hr[t.month - 1, band_of(t.hour), i, j] += 1
    for (s, e) in event_spans(pd.Series(flag)):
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
    np.savez(f'{O}/grid_cell01.npz', hours=hr, ev=ev, n_ev=n, lat=CLAT, lon=CLON)
    print('月別の事例数', n.sum(1))
