"""前線ラインが等温線を横切る度合いを、3つの引き方で比べる(2026-12-23。岡 (2026) の線を外した理由「等温線を何本も横切る」が、新しい方法でも起きないかの確認)。
  今 = 気温で引いた線(TFP = 0) / 新 = +1.0 m/s の等値線のうち温度傾度 上位20%以上で50 km以上の部分 / 岡 = 南風成分 +1.0 m/s の等値線1本の全体(長さ×平均の温度傾度が最大。kanto_oka_method.py と同じ選び方。気温の標高補正はしない)
  横切り = 線に沿った気温の変化 / 温度傾度の大きさ(平均どうしの比。0 = 等温線に平行、1 = 直角)、dT = 線の上の気温の幅(℃、5〜95%)
対象: 採用中の事例の毎時(南の型の線だけ)。
使い方: PYTHONPATH=.:<このフォルダ> python3 kanto_contour_vs_isotherm.py <hourly.pkl> <stations.csv> <data/trial>"""
import sys, pickle
import numpy as np, pandas as pd, contourpy
from multiprocessing import Pool
from scipy.interpolate import RegularGridInterpolator as RI
import kanto_grid as K
from kanto_common import load_stations
from kanto_profile_events import is_boso
from kanto_contour_front import lines_of, resample


def one(t):
    v = lambda k: np.array([A[n][k].get(t, np.nan) for n in names]); ws, wd = v('ws'), np.radians(v('wd')); V, U = -ws * np.cos(wd), -ws * np.sin(wd); V[ws == 0] = U[ws == 0] = 0
    F = K.interp(xy, v('temp'), mask); G, TFP, nx, ny = K.gradients(F); V, U = K.interp(xy, V, mask), K.interp(xy, U, mask); f = lambda a: RI((K.GY[:, 0], K.GX[0]), a, bounds_error=False); gy, gx = np.gradient(F, K.DY, K.DX); fx, fy, ft, fg = f(gx), f(gy), f(F), f(G); o = []
    def add(k, p):
        q = resample(p, 2.5); m = (q[1:] + q[:-1]) / 2; d = np.diff(q, axis=0); d /= np.hypot(*d.T)[:, None]; r = m[:, ::-1]; a, b, T = fx(r), fy(r), ft(r); ok = np.isfinite(a) & np.isfinite(b)
        if ok.mean() > .7: o.append((t, k, np.abs(a * d[:, 0] + b * d[:, 1])[ok].mean() / np.hypot(a, b)[ok].mean(), np.subtract(*np.nanpercentile(T, [95, 5])), len(m) * 2.5))
    for r in K.front_runs(G, TFP, nx, ny, V, 13.0, 50, U=U):
        if K.south_line(r) and not is_boso(r['xy']): add('今', r['xy'])
    for r in lines_of(F, V, {20: 13.0}, levs=(1.,), lmin=50):
        if not is_boso(r['xy']): add('新', r['xy'])
    c = []
    for p in contourpy.contour_generator(K.GX[0], K.GY[:, 0], np.ma.masked_invalid(V)).lines(1.):
        L = np.hypot(*np.diff(p, axis=0).T).sum(); g = np.nanmean(fg(resample(p, 2.5)[:, ::-1])) if L >= 20 else np.nan
        if np.isfinite(g): c.append((L * g, p))
    if c: add('岡', max(c, key=lambda x: x[0])[1])
    return o


A = pickle.load(open(sys.argv[1], 'rb')); S_ = load_stations(sys.argv[2]); names = [n for n in S_ if n in A]; xy = K.station_xy(S_, names); mask = K.make_mask(xy)
if __name__ == '__main__':
    X = pd.read_csv(f'{sys.argv[3]}/event_exclusions.csv', parse_dates=['start', 'end']); X = X[X.excluded.isna() & X.ty.str.contains('南')]; H = sorted({t for a, b in zip(X.start, X.end) for t in pd.date_range(a, b, freq='h')})
    with Pool(4) as p: R = pd.DataFrame([r for o in p.map(one, H, chunksize=20) for r in o], columns=['t', 'k', 'cross', 'dT', 'len'])
    print('時刻', len(H)); print(R.groupby('k')[['cross', 'dT', 'len']].quantile([.25, .5, .75]).unstack().round(2).to_string()); print('同じ時刻に3つともある場合'); w = R.groupby(['t', 'k'])[['cross', 'dT']].mean().unstack().dropna(); print(len(w), w.median().round(2).to_string()); print('横切り > 0.5', R.groupby('k').cross.apply(lambda s: (s > .5).mean()).round(2).to_dict(), ' 気温の幅 > 4℃', R.groupby('k').dT.apply(lambda s: (s > 4).mean()).round(2).to_dict())
