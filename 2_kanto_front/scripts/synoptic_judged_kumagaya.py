"""熊谷のウィンドプロファイラで、下層の冷気層とその上の暖気移流(南風)が、ユーザーの判定(局地前線20 / 局地前線ではない10)を分けるかを高さごとに調べる。
比べるため、水戸と勝浦も同じ計算をする。
使い方: python3 synoptic_judged_kumagaya.py <data>
出力: data/synoptic_judged_profiles.csv.gz(事例 × 地点 × 高さの、期間の中央値 u, v, 風速)
"""
import sys, os
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
D = sys.argv[1]; sp = pd.read_csv(f'{D}/events_226_judged.csv', parse_dates=['start', 'end']); J = pd.read_csv(f'{D}/synoptic_judged.csv').set_index('event').label
K = pd.DataFrame([(t, r.event) for r in sp.itertuples() for t in pd.date_range(r.start, r.end, freq='h')], columns=['h', 'event']).drop_duplicates('h')
def wp(y):
    f = f'{D}/windprofiler/wp_{y}.csv.gz'
    if not os.path.exists(f): return None
    w = pd.read_csv(f, parse_dates=['time'], usecols=['time', 'station', 'height_m', 'u', 'v']); w = w[w.height_m < 3200]; w['h'] = w.time.dt.round('h'); return w[w.h.isin(K.h)]
if __name__ == '__main__':
    with Pool() as p: W = pd.concat([w for w in p.map(wp, range(2009, 2026), chunksize=1) if w is not None])
    print(W.groupby('station').height_m.unique().map(sorted).to_dict())
    W['z'] = (W.height_m / 300).round().astype(int) * 300
    H = W.groupby(['h', 'station', 'z'])[['u', 'v']].mean().reset_index().merge(K, on='h'); H['spd'] = np.hypot(H.u, H.v)
    P = H.groupby(['event', 'station', 'z']).agg(u=('u', 'median'), v=('v', 'median'), spd=('spd', 'median'), n=('v', 'size')).reset_index(); P.round(2).to_csv(f'{D}/synoptic_judged_profiles.csv.gz', index=False)
    P['label'] = P.event.map(J); a = P[P.label.isin(['局地前線だけ', '総観規模の前線の影響を受けた局地前線'])]; b = P[P.label == '局地前線ではない']
    for s in ('kumagaya', 'mito', 'katsuura'):
        print('##', s)
        for z in sorted(P.z.unique()):
            x, y = a[(a.station == s) & (a.z == z)], b[(b.station == s) & (b.z == z)]
            if len(x) < 5 or len(y) < 4: continue
            f = lambda k: round(mannwhitneyu(x[k].dropna(), y[k].dropna()).statistic / x[k].count() / y[k].count(), 2)
            print(z, f'n={len(x)}/{len(y)}', *(f'{k}: AUC {f(k)} 局地 {x[k].median():.1f}[{x[k].min():.1f}〜{x[k].max():.1f}] 違う {y[k].median():.1f}[{y[k].min():.1f}〜{y[k].max():.1f}]' for k in ('v', 'spd')), sep='  ')
    V = H[H.station == 'kumagaya'].pivot_table(index=['event', 'h'], columns='z', values='v'); lo = V[[c for c in V if c <= 600]].mean(axis=1); up = V[[c for c in V if 900 <= c <= 2100]]
    Q = pd.DataFrame(dict(lo=lo, up=up.mean(axis=1), upmax=up.max(axis=1))); Q['shear'] = Q['up'] - Q.lo; Q['two'] = ((Q.lo < 0) & (Q.upmax > 2)).astype(float)
    R = Q.groupby('event').agg(lo=('lo', 'median'), up=('up', 'median'), upmax=('upmax', 'median'), up_peak=('up', 'max'), shear=('shear', 'median'), two=('two', 'mean'), n=('up', 'count')); R['label'] = R.index.map(J)
    a, b = R[R.label.isin(['局地前線だけ', '総観規模の前線の影響を受けた局地前線'])], R[R.label == '局地前線ではない']
    for k in ('lo', 'up', 'upmax', 'up_peak', 'shear', 'two'): x, y = a[k].dropna(), b[k].dropna(); print(k, 'AUC', round(mannwhitneyu(x, y).statistic / len(x) / len(y), 2), len(x), len(y), x.min().round(1), x.median().round(1), '|', y.median().round(1), y.max().round(1))
    print(R[R.label.isin(['局地前線だけ', '総観規模の前線の影響を受けた局地前線', '局地前線ではない', '判断できない'])].sort_values('up').round(1).to_string())
