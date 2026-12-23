"""前線ラインが海からの風の等値線を横切る度合いと、ラインの滑らかさの関係(2026-12-23 ユーザーの気づきの確認。条件には使っていない)。
線ごと(事例の期間の毎時、事例の条件を満たす線):
  横切り = 線に沿った風の成分の変化 / 風の成分の傾きの大きさ(線に沿った平均どうしの比)。0 = 等値線に平行、1 = 直角に横切る。南の線は南風成分、東の線は東風成分
  曲がり = 10 km ごとの点で測った向きの変化の合計(度/100 km)。小さいほど滑らか
  n15 = 1.5 m/s の等値線を横切る回数(100 km あたり)
比べるもの: 同じ線に、同じ型の別の事例の風を当てた場合の横切り(null)。
使い方: PYTHONPATH=. python3 kanto_line_vs_wind_contour.py <hourly.pkl> <stations.csv> <data(判定)> <data/trial(事例)> <出力 csv>"""
import sys, pickle
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.interpolate import RegularGridInterpolator as RI
import kanto_grid as K
from kanto_common import load_stations
from kanto_profile_events import is_boso
from kanto_profile_eval import truth


def resample(p, h):
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; q = np.linspace(0, s[-1], max(int(round(s[-1] / h)), 1) + 1)
    return np.c_[np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])]


def bend(p):
    q = np.diff(resample(p, 10), axis=0); a = np.degrees(np.arctan2(q[:, 1], q[:, 0])); L = np.hypot(*q.T).sum()
    return np.abs((np.diff(a) + 180) % 360 - 180).sum() / np.hypot(*np.diff(p, axis=0).T).sum() * 100


def cross(p, Z):
    gy, gx = np.gradient(Z, K.DY, K.DX); q = resample(p, 5); m = (q[1:] + q[:-1]) / 2; t = np.diff(q, axis=0); t /= np.hypot(*t.T)[:, None]
    f = lambda a: RI((K.GY[:, 0], K.GX[0]), a, bounds_error=False)(m[:, ::-1])
    a, b, z = f(gx), f(gy), f(Z); ok = np.isfinite(a) & np.isfinite(b)
    if ok.mean() < .7: return np.nan, np.nan
    s = z[ok] >= 1.5; L = np.hypot(*np.diff(p, axis=0).T).sum()
    return np.abs(a * t[:, 0] + b * t[:, 1])[ok].mean() / np.hypot(a, b)[ok].mean(), (s[1:] != s[:-1]).sum() / L * 100


def wind(t):
    ws = np.array([A[n].ws.get(t, np.nan) for n in names]); wd = np.radians([A[n].wd.get(t, np.nan) for n in names])
    V, U = -ws * np.cos(wd), -ws * np.sin(wd); V[ws == 0] = U[ws == 0] = 0
    return K.interp(xy, V, mask), K.interp(xy, U, mask)


def one(x):
    t, t2 = x; T = np.array([A[n].temp.get(t, np.nan) for n in names]); G, TFP, nx, ny = K.gradients(K.interp(xy, T, mask)); V, U = wind(t); V2, U2 = wind(t2); o = []
    for r in K.front_runs(G, TFP, nx, ny, V, 13.0, 50, U=U):
        if is_boso(r['xy']): continue
        r = {k: (float(v) if np.isscalar(v) else v) for k, v in r.items()}; S, E = bool(K.south_line(r)), bool(K.east_line(r)); ty = '東' if (E and not S) or (E == S and -r['wu'] > r['wv']) else '南'
        c, n15 = cross(r['xy'], V if ty == '南' else -U); c0, _ = cross(r['xy'], V2 if ty == '南' else -U2)
        o.append(dict(t=t, ok=S or E, ty=ty, len=r['len_km'], G=r['G_mean'], bend=bend(r['xy']), cross=c, cross0=c0, n15=n15))
    return o


A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
if __name__ == '__main__':
    X = pd.read_csv(f'{sys.argv[4]}/profile_events.csv', parse_dates=['start', 'end']); Q = pd.read_csv(f'{sys.argv[4]}/event_exclusions.csv'); T = truth(sys.argv[3]); T = {k: T[k] for k in ('局地20', '違う10', '総観15')}
    H = sorted({t for q in [X, *T.values()] for a, b in zip(q.start, q.end) for t in pd.date_range(a, b, freq='h')}); sh = np.random.default_rng(0).permutation(len(H))
    with Pool(4) as p: R = pd.DataFrame([r for o in p.map(one, [(t, H[j]) for t, j in zip(H, sh)], chunksize=20) for r in o])
    R.to_csv(sys.argv[5], index=False); print('時刻', len(H), '線', len(R))
