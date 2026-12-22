"""候補事例ごとに、前線の「強さ」(温度傾度と風のシアー)の時間変化を調べる(試作)。

強さの定義(境界ペアのうち風の条件を満たす組について、各時刻に計算):
  - 温度傾度 G = (T_南 - T_北) / 距離 * 20  [℃/20 km]   (南側が暖かいほど正)
  - 風のシアー Sh = Vs_南 - Vs_北  [m/s]                 (南風成分の差。大きいほど南北の風の食い違いが大きい)
  - 組の条件: 距離35 km以内、南側 Vs >= +1、北側 Vs <= 0 (気温の条件は付けない: 傾度として測るため)
  各時刻で「3番目に大きい」値を、前線の強さ G3、Sh3 とする(1組だけの外れ値に左右されないため)。
事例ごとに、事例の6時間前〜6時間後で G3 と Sh3 の最大値、および G3 が一定以上の時間数を出す。
使い方: python3 kanto_front_intensity.py <hourly.pkl> <stations.csv> <events csvのフォルダ> <出力csv>
"""
import sys, glob, math
import numpy as np, pandas as pd
from kanto_front_hourly import load_stations


def third(row):
    v = np.sort(row.dropna().values)
    return v[-3] if len(v) >= 3 else np.nan


def intensity(A, S):
    names = [n for n in S if n in A]; idx = A[names[0]].index
    T = pd.DataFrame({n: A[n].temp for n in names}); ws = pd.DataFrame({n: A[n].ws for n in names}); wd = pd.DataFrame({n: A[n].wd for n in names})
    Vs = -ws * np.cos(np.radians(wd)); Vs[ws == 0] = 0.0
    d = lambda a, b: math.hypot((S[a][1] - S[b][1]) * 111.2 * math.cos(math.radians(36)), (S[a][0] - S[b][0]) * 111.2)
    pairs = [(i, j, d(i, j)) for i in names for j in names if i != j and S[i][0] < S[j][0] and d(i, j) <= 35]
    G = np.full((len(idx), len(pairs)), np.nan); Sh = G.copy()
    for k, (i, j, dd) in enumerate(pairs):
        w = ((Vs[i] >= 1) & (Vs[j] <= 0)).values
        G[w, k] = ((T[i] - T[j]) / dd * 20).values[w]; Sh[w, k] = (Vs[i] - Vs[j]).values[w]
    G3 = pd.Series([third(pd.Series(r)) for r in G], index=idx); S3 = pd.Series([third(pd.Series(r)) for r in Sh], index=idx)
    return G3, S3


if __name__ == '__main__':
    import pickle
    A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2])
    A = {k: v.loc['2023-11-28':'2024-03-02'] for k, v in A.items()}
    G3, S3 = intensity(A, S)
    ev = pd.concat([pd.read_csv(f, parse_dates=['t_start', 't_end']) for f in sorted(glob.glob(f'{sys.argv[3]}/front_stn_events_*.csv'))]); ev = ev[ev.cand]
    rows = []
    for r in ev.itertuples():
        a = r.t_start - pd.Timedelta('6h'); b = r.t_end + pd.Timedelta('6h')
        g = G3.loc[a:b]; s = S3.loc[a:b]
        rows.append(dict(event=f'{r.t_start:%m/%d %H}', kind=r.kind, G3_max=g.max(), Sh3_max=s.max(), hours_G3_ge5=int((g >= 5).sum()), hours_G3_ge3=int((g >= 3).sum())))
    R = pd.DataFrame(rows); R.round(1).to_csv(sys.argv[4], index=False)
    print(R.round(1).to_string(index=False))
