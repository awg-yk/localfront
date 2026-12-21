"""格子の温度傾度と TFP から、毎時の前線ラインを検出し、事例にまとめる。

前線ありの時刻 = 次をすべて満たすラインがある時刻:
  1. TFP = 0 の線上で、温度傾度 G が G_THR 以上の部分が L_MIN km 以上連続する(kanto_grid.front_runs)
  2. ラインの暖気側(15 km)と寒気側(15 km)の南風成分の差 Δv、または東風成分の差 de が DV_MIN(2 m/s)以上(2026-12-21 から de を追加)
     (暖気側が南風 +1 m/s、寒気側が北風 -1 m/s のとき Δv = 2。風が前線をはさんで南寄り/北寄りに分かれていることを求める。
      Δv > 0 だけだと、夜の内陸の冷え込み(風の弱い放射冷却)による温度傾度も前線になるため)
事例 = 前線ありの時刻が連続(1時間の途切れは可)し、3時間以上続くもの。
G_THR は冬の G の分布の上位から(既定: 上位5% = 22.6 ℃/100 km、2009/10〜2024/25)。L_MIN は既定 50 km。
使い方: python3 kanto_grid_detect.py <hourly.pkl> <stations.csv> <出力フォルダ> <開始> <終了> [G_THR] [L_MIN]
"""
import sys, pickle
import numpy as np, pandas as pd
import kanto_grid as K
from kanto_common import load_stations

G_THR = 22.6; L_MIN = 50.0; DV_MIN = 2.0


def hourly_fronts(A, S, lo, hi, g_thr=G_THR, l_min=L_MIN, dv_min=DV_MIN):
    names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
    T = pd.DataFrame({n: A[n].temp for n in names}).loc[lo:hi]
    ws = pd.DataFrame({n: A[n].ws for n in names}).loc[lo:hi]; wd = pd.DataFrame({n: A[n].wd for n in names}).loc[lo:hi]
    Vs = -ws * np.cos(np.radians(wd)); Vs[ws == 0] = 0.0
    Us = -ws * np.sin(np.radians(wd)); Us[ws == 0] = 0.0       # 西風成分 u(東風成分の差 de に使う)
    rows = []
    for t in T.index:
        F = K.interp(xy, T.loc[t].values, mask); G, TFP, nx, ny = K.gradients(F)
        V = K.interp(xy, Vs.loc[t].values, mask); U = K.interp(xy, Us.loc[t].values, mask)
        runs = [r for r in K.front_runs(G, TFP, nx, ny, V, g_thr, l_min, U=U) if r['dv'] >= dv_min or r['de'] >= dv_min]
        if runs:
            r = runs[0]
            rows.append(dict(t=t, front=True, n_lines=len(runs), len_km=r['len_km'], G_mean=r['G_mean'], dv=r['dv'], lat=r['lat'], lon=r['lon'], Gmax=np.nanmax(G)))
        else:
            rows.append(dict(t=t, front=False, n_lines=0, len_km=0.0, G_mean=np.nan, dv=np.nan, lat=np.nan, lon=np.nan, Gmax=np.nanmax(G)))
    return pd.DataFrame(rows).set_index('t')


def events(H, min_h=3, gap=1):
    on = H.front.values; t = H.index; out = []; i = 0
    while i < len(on):
        if not on[i]: i += 1; continue
        last = i; j = i + 1
        while j < len(on) and j <= last + gap + 1:
            if on[j]: last = j
            j += 1
        h = H.iloc[i:last + 1]; f = h[h.front]
        if last - i + 1 >= min_h:
            # 強さの時系列: 形成(最初)、最盛期(ライン上の平均傾度×長さが最大の時刻)、衰弱(最後)
            score = f.G_mean * f.len_km
            out.append(dict(start=t[i], end=t[last], hours=last - i + 1, front_hours=len(f), peak=score.idxmax(),
                            max_len_km=f.len_km.max(), G_mean=f.G_mean.mean(), dv_mean=f.dv.mean(),
                            lat_start=f.lat.iloc[0], lat_end=f.lat.iloc[-1]))
        i = last + 1
    return pd.DataFrame(out)


if __name__ == '__main__':
    A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); O = sys.argv[3]
    lo, hi = sys.argv[4], sys.argv[5]
    g = float(sys.argv[6]) if len(sys.argv) > 6 else G_THR; l = float(sys.argv[7]) if len(sys.argv) > 7 else L_MIN
    H = hourly_fronts(A, S, lo, hi, g, l)
    E = events(H)
    tag = f'{lo[:7]}_{hi[:7]}_G{g:g}_L{l:g}'
    H.to_csv(f'{O}/grid_front_hourly_{tag}.csv'); E.to_csv(f'{O}/grid_front_events_{tag}.csv', index=False)
    pd.options.display.width = 220
    print(f'前線ありの時間 {int(H.front.sum())}/{len(H)}  事例 {len(E)}')
    print(E.assign(start=E.start.dt.strftime('%m/%d %H'), end=E.end.dt.strftime('%m/%d %H'), peak=E.peak.dt.strftime('%m/%d %H')).round(1).to_string(index=False))
