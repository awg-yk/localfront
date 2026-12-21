"""5 km格子(0.05°)ごとに、格子法で検出した前線ラインが通った「事例の回数」と「時間」を数える。

数え方
  - 毎時の前線ライン(TFP=0 の線のうち、温度傾度 >= G_THR、長さ >= L_MIN、風の差 Δv >= DV_MIN を満たす部分。
    kanto_grid_detect と同じ条件)を、2 km刻みの点に分け、各点が入る格子セルにそのラインが通ったと数える。
  - 時間: その時刻にラインが通ったセルに +1(同じ時刻に複数のラインが同じセルを通っても +1)。
  - 事例: 事例(前線ありの時刻が連続し3時間以上、1時間の途切れ可)の間に、一度でもラインが通ったセルに +1(1事例につき1回)。
対象: 2009/10〜2024/25 の16冬(12〜2月)。4つのプロセスで冬ごとに並列計算する。
使い方: python3 kanto_grid_cells.py <hourly.pkl> <stations.csv> <出力フォルダ(csv)> <図の出力フォルダ>
"""
import sys, pickle
import numpy as np, pandas as pd
from multiprocessing import Pool
import kanto_grid as K, kanto_grid_detect as D
from kanto_common import load_stations

NY, NX = len(K.LAT), len(K.LON)


def cells_of(xy):
    """ライン(km座標の折れ線)が通る格子セルの (行, 列) の集合。"""
    if len(xy) < 2: return set()
    seg = np.hypot(*np.diff(xy, axis=0).T); s = np.r_[0, np.cumsum(seg)]
    pts = np.c_[np.interp(np.arange(0, s[-1] + 1e-9, 2.0), s, xy[:, 0]), np.interp(np.arange(0, s[-1] + 1e-9, 2.0), s, xy[:, 1])]
    lon = pts[:, 0] / K.KX + 140; lat = pts[:, 1] / K.KY + 36
    ix = np.rint((lon - K.LON[0]) / 0.05).astype(int); iy = np.rint((lat - K.LAT[0]) / 0.05).astype(int)
    ok = (ix >= 0) & (ix < NX) & (iy >= 0) & (iy < NY)
    return set(zip(iy[ok], ix[ok]))


def event_spans(front, min_h=3, gap=1):
    """前線あり(True)の時刻が連続(gap 時間までの途切れは可)し、min_h 時間以上続く区間 (開始, 終了) のリスト。
    kanto_grid_detect.events と同じ規則(強さの計算を除く)。"""
    on = front.values; t = front.index; out = []; i = 0
    while i < len(on):
        if not on[i]: i += 1; continue
        last = i; j = i + 1
        while j < len(on) and j <= last + gap + 1:
            if on[j]: last = j
            j += 1
        if last - i + 1 >= min_h: out.append((t[i], t[last]))
        i = last + 1
    return out


def one_winter(y):
    names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
    lo, hi = f'{y}-12-01 01:00', f'{y+1}-03-01 00:00'
    T = pd.DataFrame({n: A[n].temp for n in names}).loc[lo:hi]
    ws = pd.DataFrame({n: A[n].ws for n in names}).loc[lo:hi]; wd = pd.DataFrame({n: A[n].wd for n in names}).loc[lo:hi]
    Vs = -ws * np.cos(np.radians(wd)); Vs[ws == 0] = 0.0
    Us = -ws * np.sin(np.radians(wd)); Us[ws == 0] = 0.0       # 西風成分 u(東風成分の差 de に使う)
    hours = np.zeros((NY, NX), int); per_hour = {}; flag = {}
    for t in T.index:
        if t.month not in (12, 1, 2): continue
        F = K.interp(xy, T.loc[t].values, mask); G, TFP, nx, ny = K.gradients(F); V = K.interp(xy, Vs.loc[t].values, mask); U = K.interp(xy, Us.loc[t].values, mask)
        runs = [r for r in K.front_runs(G, TFP, nx, ny, V, D.G_THR, D.L_MIN, U=U) if K.wind_ok(r)]
        flag[t] = bool(runs)
        if runs:
            c = set()
            for r in runs: c |= cells_of(r['xy'])
            per_hour[t] = c
            for (i, j) in c: hours[i, j] += 1
    Ev = event_spans(pd.Series(flag))
    ev_cnt = np.zeros((NY, NX), int)
    for (e_start, e_end) in Ev:
        c = set()
        for t in pd.date_range(e_start, e_end, freq='h'):
            c |= per_hour.get(t, set())
        for (i, j) in c: ev_cnt[i, j] += 1
    return y, hours, ev_cnt, len(Ev)


if __name__ == '__main__':
    A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); O, FIG = sys.argv[3], sys.argv[4]
    with Pool(4) as p:
        res = p.map(one_winter, range(2009, 2025))
    hours = sum(r[1] for r in res); ev = sum(r[2] for r in res); nev = sum(r[3] for r in res)
    np.savez(f'{O}/grid_cell_counts.npz', hours=hours, events=ev, lat=K.LAT, lon=K.LON)
    rows = [dict(lat=K.LAT[i], lon=K.LON[j], events=int(ev[i, j]), hours=int(hours[i, j])) for i in range(NY) for j in range(NX) if hours[i, j] > 0]
    pd.DataFrame(rows).to_csv(f'{O}/grid_cell_counts.csv', index=False)
    print('総事例数', nev, ' 事例が1回以上通ったセル', int((ev > 0).sum()), ' 最大', int(ev.max()), ' 時間の最大', int(hours.max()))
