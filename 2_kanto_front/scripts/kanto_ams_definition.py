"""沿岸前線の定義(AMS Glossary。荒木 2015「天気」62, 541-543 が引用: 顕著な水平温度勾配 5〜10℃/10 km、明瞭な低気圧性の水平風の変化、厚さが一般に1 km 以下のメソスケールの前線帯)に、検出した事例が合うかを確かめる。検出の条件には使わない。
毎時(寒冷前線などが入る前まで): 前線ライン(kanto_front_line)の上の相対渦度(ならした風。正 = 低気圧性)、温度傾度の平均と最大(補間した格子)、線をまたぐ2地点(DMAX km 以内)の気温差の最大[℃/10 km]、熊谷の寒気の層の厚さ(kanto_profile_runs.flags の dep)
使い方: python3 kanto_ams_definition.py <hourly.pkl> <地点.csv> <data> <event_exclusions.csv(300事例の残す・切るを反映したもの)> <出力.csv>"""
import sys, pickle
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.interpolate import RegularGridInterpolator as RI
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_front_line as FL
from kanto_common import load_stations
from kanto_profile_runs import flags
DMAX, THR = 20, 13.0
AX = (K.GY[:, 0], K.GX[0])


def one(k):
    F = K.interp(xy, T[k], mask)
    if np.isnan(F).all(): return None
    V, U = K.interp(xy, Vs[k], mask), K.interp(xy, Us[k], mask); L = FL.lines(F, V, U, [THR])
    if not L: return None
    G = K.gradients(F)[0]; v, u = FL.smooth(V, FL.SIG), FL.smooth(U, FL.SIG); Z = np.gradient(v, K.DY, K.DX)[1] - np.gradient(u, K.DY, K.DX)[0]
    P = np.concatenate([l['xy'] for l in L]); N = np.concatenate([l['wn'] for l in L]); z = RI(AX, Z, bounds_error=False)(P[:, ::-1]) * 1e-3; g = RI(AX, G, bounds_error=False)(P[:, ::-1])
    d, i = cKDTree(P).query(xy); s = np.sum((xy - P[i]) * N[i], axis=1); a, b = PA; dt = np.where((s[a] > 0) & (d[a] < DMAX) & (s[b] < 0) & (d[b] < DMAX), T[k][a] - T[k][b], np.nan) / PD * 10
    return k, np.nanmean(z) * 1e4, np.nanmean(z > 0), np.nanmean(g), np.nanmax(g), np.nanmax(dt) if np.isfinite(dt).any() else np.nan


if __name__ == '__main__':
    A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); D, X, O = sys.argv[3:6]; names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
    E = pd.read_csv(X, parse_dates=['start', 'end']); E = E[(E.event <= 300) & E.excluded.isna()]; I = pd.DatetimeIndex(np.unique(np.concatenate([pd.date_range(a, b, freq='h') for a, b in zip(E.start, E.end)])))
    T, ws, wd = (np.array([A[n][c].reindex(I).values for n in names]).T.astype(float) for c in ('temp', 'ws', 'wd')); del A; Vs, Us = (np.where(ws == 0, 0.0, -ws * f(np.radians(wd))) for f in (np.cos, np.sin))
    q = np.array([(i, j) for i in range(len(xy)) for j in range(len(xy)) if i != j and np.hypot(*(xy[i] - xy[j])) <= DMAX]); PA = q.T; PD = np.hypot(*(xy[q[:, 0]] - xy[q[:, 1]]).T)
    with Pool(4) as p: R = [r for r in p.imap(one, range(len(I)), chunksize=40) if r]
    H = pd.DataFrame(R, columns='k vort cyc G Gmax pair'.split()); H.index = I[H.k]; f = flags(D); o = []
    for e in E.itertuples(): x = H[e.start:e.end]; dep = f.dep[e.start:e.end].dropna(); dep = dep[dep > 0]; o.append((e.event, len(x), x.vort.median(), (x.vort > 0).mean(), x.G.median(), x.Gmax.max(), x.pair.max(), x.pair.median(), dep.median() if len(dep) >= 3 else np.nan))
    R = pd.DataFrame(o, columns='event hours vort cyc G Gmax pair pair_med dep'.split()); R.round(3).to_csv(O, index=False)
    print('事例', len(R), '時刻', len(H), '2地点の組', len(q) // 2, ' 60地点の最寄りの距離の中央値', round(np.median(cKDTree(xy).query(xy, k=2)[0][:, 1]), 1))
    print('渦度(1e-4/s) 毎時 中央値', round(H.vort.median(), 2), ' 正の時刻', round((H.vort > 0).mean(), 3), ' 事例の中央値が正', (R.vort > 0).sum(), ' 負の事例', R.event[R.vort <= 0].tolist())
    print('温度傾度 [℃/10 km] 線の平均', (H.G / 10).describe()[['25%', '50%', '75%', 'max']].round(2).to_dict(), ' 線の上の最大', (H.Gmax / 10).describe()[['50%', 'max']].round(2).to_dict())
    print('線をまたぐ2地点 [℃/10 km] 毎時の最大の中央値', round(H.pair.median(), 2), ' 事例の最大の中央値', round(R.pair.median(), 2), ' 5以上になる事例', (R.pair >= 5).sum(), ' 3以上', (R.pair >= 3).sum())
    print('寒気の層', R.dep.notna().sum(), '事例 中央値', R.dep.median(), ' 1000 m 以下(段は300 mおき、900まで)', (R.dep <= 900).sum(), ' 1200', (R.dep == 1200).sum(), ' 厚い', R[R.dep > 1200][['event', 'dep']].values.tolist())
