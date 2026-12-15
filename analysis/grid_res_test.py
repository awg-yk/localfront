"""格子の細かさ(0.05° と 0.1°)で、前線の検出結果が変わるかを確かめる(2023/24冬)。

手順:
 1. kanto_grid の格子を 0.1° に置き換える(LON, LAT, DX, DY, GX, GY を差し替える。関数はこれらを呼び出し時に参照する)。
 2. 0.1°格子での冬の温度傾度の分布(16冬、6時間おきに間引き)から、上位5%の値を求める
    (格子が粗いと傾度の山が低く出るので、しきい値もその格子で決め直すのが公平)。
 3. 2023/24冬を、(a) 0.1°・しきい値22.6(0.05°と同じ値) (b) 0.1°・0.1°で決め直した上位5% で検出し、
    0.05°の結果(既存の grid_front_events_2023-12_2024-02_G22.6_L50.csv)と比べる。
使い方: python3 grid_res_test.py <hourly.pkl> <stations.csv> <out/data>
"""
import sys, pickle, math
import numpy as np, pandas as pd
from multiprocessing import Pool
import kanto_grid as K, kanto_grid_detect as D
from kanto_front_hourly import load_stations


def set_res(step):
    K.LON = np.round(np.arange(139.0, 141.0001, step), 3); K.LAT = np.round(np.arange(34.9, 37.2001, step), 3)
    K.DX = step * K.KX; K.DY = step * K.KY
    K.GX, K.GY = np.meshgrid((K.LON - 140) * K.KX, (K.LAT - 36) * K.KY)


def clim_winter(y):
    set_res(0.1)
    names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
    T = pd.DataFrame({n: A[n].temp for n in names}).loc[f'{y}-12-01 01:00':f'{y+1}-03-01 00:00']
    out = []
    for t in T.index[::6]:
        F = K.interp(xy, T.loc[t].values, mask); G = K.gradients(F)[0]; g = G[mask]; out.append(g[np.isfinite(g)])
    return np.concatenate(out)


def days(E):
    s = set()
    for r in E.itertuples():
        for d in pd.date_range(r.start.normalize(), r.end.normalize()): s.add(d.date())
    return s


if __name__ == '__main__':
    A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); O = sys.argv[3]
    import os
    cache = f'{O}/grid_res_test_clim01.npy'                       # 0.1°格子の上位値(計算に時間がかかるので保存して再利用)
    if os.path.exists(cache): v = np.load(cache)
    else:
        with Pool(4) as p: g = np.concatenate(p.map(clim_winter, range(2009, 2025)))
        v = np.array([np.percentile(g, 100 - k) for k in (50, 10, 5, 3, 1)]); np.save(cache, v)
    q = dict(zip((50, 10, 5, 3, 1), map(float, v)))
    print('0.1°格子の冬の温度傾度(上位%: 値)', {k: round(v, 1) for k, v in q.items()})
    set_res(0.1)
    lo, hi = '2023-12-01 01:00', '2024-03-01 00:00'
    E05 = pd.read_csv(f'{O}/grid_front_events_2023-12_2024-02_G22.6_L50.csv', parse_dates=['start', 'end', 'peak'])
    R = {'0.05deg G22.6': E05}
    for lab, thr in (('0.1deg G22.6', 22.6), (f'0.1deg G{q[5]:.1f}(top5%)', q[5]), (f'0.1deg G{q[10]:.1f}(top10%)', q[10])):
        R[lab] = D.events(D.hourly_fronts(A, S, lo, hi, g_thr=thr))
    # ラベルの日付は '2024-02-15_night' のような書き方もあるので、先頭10文字を日付とする。同じ日に複数のラベルがありうるので組のリストにする
    L = pd.read_csv(f'{O}/front_event_labels.csv'); lab = [(pd.Timestamp(str(d)[:10]).date(), l) for d, l in zip(L.date, L.label)]
    lines = ['# 格子の細かさによる検出の違い(2023/24冬)', '',
             f'0.1°格子の冬の温度傾度の上位5% = {q[5]:.1f} ℃/100 km(0.05°格子では22.6)。上位10% {q[10]:.1f}、3% {q[3]:.1f}、中央値 {q[50]:.1f}。', '',
             '| 設定 | 事例数 | 事例の日 | 目視「前線」の日 | 目視「弱い」 | 目視「前線でない」 |', '|---|---|---|---|---|---|']
    for k, E in R.items():
        ds = days(E); cnt = lambda key: sum(1 for d, l in lab if l == key and d in ds)
        f, w, nf = cnt('front'), cnt('front_weak'), cnt('not_front'); nfr = sum(1 for d, l in lab if l == 'front')
        lines.append(f'| {k} | {len(E)} | {", ".join(e.start.strftime("%m/%d %H時") for e in E.itertuples())} | {f}/{nfr} | {w} | {nf} |')
    open(f'{O}/grid_res_test.md', 'w').write('\n'.join(lines)); print('\n'.join(lines))
