"""5 km格子ごとの前線通過回数を、月別(12・1・2月)と時間帯別(JST 4区分)に分けて数える。
kanto_grid_cells.py と同じ検出条件。時刻は観測の「終わり」の時刻(JST)。
  - 時間数(hours): その時刻にラインが通ったセルに+1し、その時刻の月・時間帯の配列に足す。
  - 事例数(events): 事例の開始時刻の月・時間帯に分類し、事例の間に一度でもラインが通ったセルに+1(1事例1回)。
時間帯: 夜中 00-05時、朝 06-11時、昼 12-17時、夜 18-23時。
使い方: python3 kanto_grid_cells_split.py <hourly.pkl> <stations.csv> <出力フォルダ>
出力: grid_cell_split.npz(hours_m, ev_m: [3,NY,NX] 月別、hours_b, ev_b: [4,NY,NX] 時間帯別、n_ev_m, n_ev_b)
"""
import sys, pickle
import numpy as np, pandas as pd
from multiprocessing import Pool
import kanto_grid as K, kanto_grid_detect as D
from kanto_grid_cells import cells_of, event_spans, NY, NX
from kanto_common import load_stations

MON = [12, 1, 2]; BANDS = [(0, 5), (6, 11), (12, 17), (18, 23)]
band_of = lambda h: [i for i, (a, b) in enumerate(BANDS) if a <= h <= b][0]


def one_winter(y):
    names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
    lo, hi = f'{y}-12-01 01:00', f'{y+1}-03-01 00:00'
    T = pd.DataFrame({n: A[n].temp for n in names}).loc[lo:hi]
    ws = pd.DataFrame({n: A[n].ws for n in names}).loc[lo:hi]; wd = pd.DataFrame({n: A[n].wd for n in names}).loc[lo:hi]
    Vs = -ws * np.cos(np.radians(wd)); Vs[ws == 0] = 0.0
    Us = -ws * np.sin(np.radians(wd)); Us[ws == 0] = 0.0       # 西風成分 u(東風成分の差 de に使う)
    hm = np.zeros((3, NY, NX), int); hb = np.zeros((4, NY, NX), int); em = np.zeros((3, NY, NX), int); eb = np.zeros((4, NY, NX), int)
    nm = np.zeros(3, int); nb = np.zeros(4, int); per_hour = {}; flag = {}
    for t in T.index:
        if t.month not in MON: continue
        F = K.interp(xy, T.loc[t].values, mask); G, TFP, nx, ny = K.gradients(F); V = K.interp(xy, Vs.loc[t].values, mask); U = K.interp(xy, Us.loc[t].values, mask)
        runs = [r for r in K.front_runs(G, TFP, nx, ny, V, D.G_THR, D.L_MIN, U=U) if K.wind_ok(r)]
        flag[t] = bool(runs)
        if runs:
            c = set()
            for r in runs: c |= cells_of(r['xy'])
            per_hour[t] = c; m = MON.index(t.month); b = band_of(t.hour)
            for (i, j) in c: hm[m, i, j] += 1; hb[b, i, j] += 1
    for (s, e) in event_spans(pd.Series(flag)):
        c = set()
        for t in pd.date_range(s, e, freq='h'): c |= per_hour.get(t, set())
        m = MON.index(s.month); b = band_of(s.hour); nm[m] += 1; nb[b] += 1
        for (i, j) in c: em[m, i, j] += 1; eb[b, i, j] += 1
    return hm, hb, em, eb, nm, nb


if __name__ == '__main__':
    A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); O = sys.argv[3]
    with Pool(4) as p: res = p.map(one_winter, range(2009, 2025))
    hm, hb, em, eb, nm, nb = [sum(r[k] for r in res) for k in range(6)]
    np.savez(f'{O}/grid_cell_split.npz', hours_m=hm, hours_b=hb, ev_m=em, ev_b=eb, n_ev_m=nm, n_ev_b=nb, lat=K.LAT, lon=K.LON)
    print('月別の事例数(12,1,2月)', nm, '時間帯別の事例数(0-5,6-11,12-17,18-23時)', nb)
    print('月別の前線時間(全セル合計)', hm.sum(axis=(1, 2)), ' 時間帯別', hb.sum(axis=(1, 2)))
