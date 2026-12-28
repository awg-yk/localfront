"""不連続線を、F(前線形成関数)の大きさから決めた1本の温度の等温線にしたらどうなるか(試し、2026-12-28、ユーザーの質問。採用していない)。温度の決め方は3通り:
  A = F > 0 の全格子の気温を F の重みで平均した温度(1時刻に1つ。今の線の T* から「近さの重み」をなくしたもの)
  B = 線に沿った F の合計(F の平均 × 長さ)が一番大きい等温線(0.5 ℃おきに調べる)
  C = F が一番大きい格子の気温
ほかの決まり(10 km でならす、F > 0 が50 km 以上、20 km までの途切れ、型の向き、熊谷が暖かい側の線は使わない)は今の線(kanto_front_line.py)と同じ。A・C は、その温度の等温線のうち条件を満たす部分をすべて、B は1本だけを使う。海からの風の条件を満たす時刻だけ計算する。
使い方: python3 kanto_single_isotherm_test.py <hourly.pkl> <地点.csv> <data> <出力.pkl> [時刻の数(試し)]"""
import sys, pickle, time
from multiprocessing import get_context
import numpy as np, pandas as pd
import kanto_grid as K, kanto_front_line as FL, kanto_strong_lines as SL
from kanto_profile_runs import flags
from kanto_common import load_stations
STEP_T = 0.5; CENTER, SMOOTH, FGEN = FL.band_center, FL.smooth, FL.frontogenesis


def pairmax(m, T):
    s = SL.sides(xy, A, B, m); v = ((T[A] - T[B]) * s / np.minimum(d, 10) * 10)[s != 0]; v = v[np.isfinite(v)]; return round(float(v.max()), 3) if len(v) else np.nan


def one(i):
    F, V, U = (K.interp(xy, z[i], mask) for z in (TT, VV, UU)); o = dict(now=[], A=[], B=[], C=[])
    if np.isnan(F).all() or np.isnan(V).all(): return i, o
    S, Vs, Us = (SMOOTH(z, FL.SIG) for z in (F, V, U)); H = FGEN(S, Vs, Us); w = np.where(np.isfinite(H) & np.isfinite(S), np.clip(H, 0, None), 0)
    key = lambda m, c=np.nan: dict(xy=m['xy'].astype('f4'), len=m['len'], G=m['G'], ff=m['ff'], dt=pairmax(m, TT[i]), wn=m['wn'].astype('f4'), c=c)
    FL.smooth = lambda z, s: S if z is F else Vs if z is V else Us; FL.frontogenesis = lambda *a: H      # ならしと F は1回だけ計算する
    try:
        FL.band_center = CENTER; o['now'] = [key(m) for m in FL.band_lines(F, V, U, 0.0)]
        if not w.any(): return i, o
        def at(c): FL.band_center = lambda T, H_: T - c; return FL.band_lines(F, V, U, 0.0)
        a, c = float((w * np.nan_to_num(S)).sum() / w.sum()), float(S.flat[w.argmax()]); o['A'] = [key(m, a) for m in at(a)]; o['C'] = [key(m, c) for m in at(c)]
        q = [(m['ff'] * m['len'], float(b), m) for b in np.arange(np.ceil(np.nanmin(S) / STEP_T) * STEP_T, np.nanmax(S), STEP_T) for m in at(b)]
        if q: _, b, m = max(q, key=lambda r: r[0]); o['B'] = [key(m, b)]
    finally: FL.smooth, FL.frontogenesis, FL.band_center = SMOOTH, FGEN, CENTER
    return i, o


if __name__ == '__main__':
    P = pickle.load(open(sys.argv[1], 'rb')); S_ = load_stations(sys.argv[2]); f = flags(sys.argv[3]); H = f.index[(f.sea_cho | f.sea_tat).values]
    if len(sys.argv) > 5: H = H[::len(H) // int(sys.argv[5])]
    N = [n for n in S_ if n in P]; xy = K.station_xy(S_, N); mask = K.make_mask(xy); A, B = np.triu_indices(len(N), 1); q = SL.neighbours(xy); A, B = A[q], B[q]; d = np.hypot(*(xy[A] - xy[B]).T)
    g = lambda k: np.array([P[n][k].reindex(H).values for n in N], float).T; TT, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); VV, UU = -ws * np.cos(wd), -ws * np.sin(wd); VV[ws == 0] = UU[ws == 0] = 0.0; del P
    t0 = time.time()
    with get_context('fork').Pool(4) as p: R = p.map(one, range(len(H)), chunksize=16)
    pickle.dump({H[i]: o for i, o in R}, open(sys.argv[4], 'wb')); print(len(H), '時刻', round(time.time() - t0), '秒')
