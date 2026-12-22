"""ユーザーの判定(局地前線 20 = 局地前線だけ + 影響を受けた、局地前線ではない 10)が、観測値で見分けられるかを調べる。
全226事例について、事例の期間の値を計算して data/synoptic_judged_features.csv に書き、2つの分類を分ける力(AUC。1 = 完全、0.5 = 分けられない)を出す。
  v_kat / v_mito / v_kuma … ウィンドプロファイラ(394〜985 m)の南風成分の中央値。sp_* は風速。v_3 は3地点の平均、vmax_3 は毎時の3地点平均の最大
  ws60 … 60地点の平均風速の中央値、oshima_v … 大島の南風成分、dT / Vw … 前線の両側の気温差 / 暖かい側の南風、p_change … 気圧の変化
使い方: python3 synoptic_judged_features.py <hourly.pkl> <stations.csv> <data>
"""
import sys, pickle, os
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
from kanto_common import load_stations
A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); D = sys.argv[3]
sp = pd.read_csv(f'{D}/events_226_judged.csv', parse_dates=['start', 'end']); T = pd.DatetimeIndex(np.unique(np.concatenate([pd.date_range(a, b, freq='h').values for a, b in zip(sp.start, sp.end)])))


def wp(y):
    f = f'{D}/windprofiler/wp_{y}.csv.gz'
    if not os.path.exists(f): return None
    w = pd.read_csv(f, parse_dates=['time'], usecols=['time', 'station', 'height_m', 'u', 'v']); w = w[w.height_m.between(300, 1100)]; w['h'] = w.time.dt.round('h'); return w[w.h.isin(T)]


with Pool() as p: W = pd.concat([w for w in p.map(wp, sorted(set(T.year)), chunksize=1) if w is not None])
W = W.groupby(['h', 'station'])[['u', 'v']].mean().unstack(); U, V = W['u'], W['v']; SPD = np.hypot(U, V)
ws = pd.DataFrame({n: A[n].ws.reindex(T) for n in S if n in A}).mean(axis=1)
o = [n for n in A if '大島' in n][0]; D16 = {k: i * 22.5 for i, k in enumerate('北 北北東 北東 東北東 東 東南東 南東 南南東 南 南南西 南西 西南西 西 西北西 北西 北北西'.split())}
def vcomp(a):
    d = a.wd.map(D16) if a.wd.dtype == object or str(a.wd.dtype).startswith('str') else a.wd
    return (-a.ws * np.cos(np.radians(pd.to_numeric(d, errors='coerce')))).fillna(a.ws.where(a.ws < .3, np.nan) * 0)
ov = vcomp(A[o]); ev = pd.read_csv(f'{D}/../../archive/5_top5pct_180events/data/speed_events_all.csv').set_index('event'); c = pd.read_csv(f'{D}/synoptic_clues.csv').set_index('event'); R = []
for r in sp.itertuples():
    h = pd.date_range(r.start, r.end, freq='h'); v, s = V.reindex(h), SPD.reindex(h); d = dict(event=r.event, start=r.start, end=r.end, night=np.mean((h.hour >= 17) | (h.hour <= 7)))
    for k, n in (('kat', 'katsuura'), ('mito', 'mito'), ('kuma', 'kumagaya')): d['v_' + k] = v[n].median(); d['sp_' + k] = s[n].median()
    m = v.mean(axis=1); d['v_3'] = m.median(); d['vmax_3'] = m.max(); d['sp_3'] = s.mean(axis=1).median(); d['ws60'] = ws.reindex(h).median(); d['oshima_v'] = ov.reindex(h).median()
    for k in ('dT', 'Vw', 'G', 'inland_cooling', 'activity', 'lat_range', 'dur'): d[k] = ev[k].get(r.event, np.nan)
    d['p_change'] = c.p_change.get(r.event); R.append(d)
R = pd.DataFrame(R); J = pd.read_csv(f'{D}/synoptic_judged.csv').set_index('event').label; R['label'] = R.event.map(J); R.round(3).to_csv(f'{D}/synoptic_judged_features.csv', index=False)
a = R[R.label.isin(['局地前線だけ', '総観規模の前線の影響を受けた局地前線'])]; b = R[R.label == '局地前線ではない']; s = R[R.label == '総観規模の前線']; Q = []
for k in R.columns[3:-1]:
    x, y = a[k].dropna(), b[k].dropna(); u = mannwhitneyu(x, y).statistic / len(x) / len(y); Q.append((k, max(u, 1 - u), x.median(), x.min(), x.max(), y.median(), y.min(), y.max(), s[k].median(), len(x), len(y)))
print(pd.DataFrame(Q, columns='量 AUC 局地_中央 局地_最小 局地_最大 違う_中央 違う_最小 違う_最大 総観_中央 n1 n2'.split()).sort_values('AUC', ascending=False).round(2).to_string(index=False))
