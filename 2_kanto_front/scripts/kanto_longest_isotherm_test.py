"""不連続線を「F > 0 の部分が一番長い等温線」(1時刻に1本)にしたらどうなるか(試し、2026-12-28、ユーザーの質問。採用していない)。
等温線は STEP_T ℃おき。ほかの決まり(10 km でならす、50 km 以上、20 km までの途切れ、型の向き、熊谷が暖かい側の線は使わない)は今の線(kanto_front_line.py)と同じ。
海からの風の条件を満たす時刻だけ計算する。
使い方: python3 kanto_longest_isotherm_test.py <hourly.pkl> <地点.csv> <data> <出力.pkl> [時刻の数(速さを見る試し)]"""
import sys, pickle, time
from multiprocessing import get_context
import numpy as np, pandas as pd
import kanto_grid as K, kanto_front_line as FL, kanto_strong_lines as SL
from kanto_profile_runs import flags
from kanto_common import load_stations
STEP_T = 0.5; CENTER = FL.band_center


def pairmax(m, T):
    s = SL.sides(xy, A, B, m); v = ((T[A] - T[B]) * s / np.minimum(d, 10) * 10)[s != 0]; v = v[np.isfinite(v)]; return round(float(v.max()), 3) if len(v) else np.nan


def one(i):
    F, V, U = (K.interp(xy, z[i], mask) for z in (TT, VV, UU)); key = lambda m: dict(xy=m['xy'].astype('f4'), len=m['len'], G=m['G'], ff=m['ff'], dt=pairmax(m, TT[i]), wn=m['wn'].astype('f4'))
    if np.isnan(F).all() or np.isnan(V).all(): return i, [], []
    FL.band_center = CENTER; now = [key(m) for m in FL.band_lines(F, V, U, 0.0)]; o = []
    S = FL.smooth(F, FL.SIG)
    for c in np.arange(np.ceil(np.nanmin(S) / STEP_T) * STEP_T, np.nanmax(S), STEP_T):
        FL.band_center = lambda T, H, c=c: T - c; L = FL.band_lines(F, V, U, 0.0)
        if L: o.append((float(c), L[0]))
    FL.band_center = CENTER; o.sort(key=lambda r: -r[1]['len'])
    return i, now, [dict(key(m), c=c) for c, m in o if m['len'] >= .9 * o[0][1]['len']]      # 一番長い線と、長さがその9割以上のほかの温度の線


if __name__ == '__main__':
    P = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); f = flags(sys.argv[3]); H = f.index[(f.sea_cho | f.sea_tat).values]
    if len(sys.argv) > 5: H = H[::len(H) // int(sys.argv[5])]
    N = [n for n in S if n in P]; xy = K.station_xy(S, N); mask = K.make_mask(xy); A, B = np.triu_indices(len(N), 1); q = SL.neighbours(xy); A, B = A[q], B[q]; d = np.hypot(*(xy[A] - xy[B]).T)
    g = lambda k: np.array([P[n][k].reindex(H).values for n in N], float).T; TT, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); VV, UU = -ws * np.cos(wd), -ws * np.sin(wd); VV[ws == 0] = UU[ws == 0] = 0.0; del P
    t0 = time.time()
    with get_context('fork').Pool(4) as p: R = p.map(one, range(len(H)), chunksize=16)
    pickle.dump({H[i]: (a, b) for i, a, b in R}, open(sys.argv[4], 'wb')); print(len(H), '時刻', round(time.time() - t0), '秒')
