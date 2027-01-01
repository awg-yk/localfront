"""検出の条件② 気温差の広がり(2027-01-01 ユーザーが採用)。地点の観測だけで、毎時に計算する(格子の補間や線は使わない)。
  組 = 隣どうしの2地点(ドロネーの網、DMAX = 40 km 以内)で、気温差が T_MIN = 5 ℃ 以上(10 km より近い組だけ ℃/10 km)、かつ、暖かい側の地点だけに海からの風がある(南風か東風の成分が、暖かい側で W_LV = 1 m/s 以上、冷たい側で 1 m/s 未満。南風と東風は別々に調べ、どちらかが当てはまればよい)
  広がり span = 組の中点どうしの、一番遠い距離(km)。組が1つだけなら 0、なければ欠測
  条件② = span が SPAN = 50 km 以上(アメダスの間隔の約2倍)。組は40 km 以内なので、同じ地点を使う2組の中点は40 km 以内に収まる。だから1地点だけの暖かさや冷えでは、条件を満たさない
出力: <data>/pair_span.csv.gz(t, n5 = 5 ℃以上の組の数(風は問わない), n = 組の数, span, a・b = 一番遠い2組の地点名(暖かい側-冷たい側))
使い方: python3 kanto_pair_span.py <hourly.pkl> <地点.csv> <data>"""
import sys, pickle
import numpy as np, pandas as pd
import kanto_grid as K, kanto_strong_lines as SL, kanto_front_line as FL
from kanto_common import load_stations
SPAN = 50.0


def read(D): return pd.read_csv(f'{D}/pair_span.csv.gz', index_col='t', parse_dates=True)


def pairs(xy):
    """隣どうしの組(地点の番号 A, B)"""
    A, B = np.triu_indices(len(xy), 1); k = SL.neighbours(xy); return A[k], B[k]


def warm_sea(T, V, U, A, B, DS):
    """T・V(南風成分)・U(西風成分) = (時刻, 地点)。戻り値 = 5 ℃以上か(時刻, 組)、条件②に数える組か、暖かい側・冷たい側の地点の番号"""
    d = T[:, A] - T[:, B]; v = np.nan_to_num((np.abs(d) / np.minimum(DS, 10) * 10).round(3)) >= SL.T_MIN; h, c, r = np.where(d > 0, A, B), np.where(d > 0, B, A), np.arange(len(T))[:, None]; w = FL.W_LV
    with np.errstate(invalid='ignore'): return v, v & (((V[r, h] >= w) & (V[r, c] < w)) | ((-U[r, h] >= w) & (-U[r, c] < w))), h, c


def span(ok, xy, A, B):
    """1時刻の、数える組 ok から (組の番号, 広がり km, 一番遠い2組の位置)。組がなければ ([], nan, None)"""
    k = np.flatnonzero(ok)
    if not len(k): return k, np.nan, None
    M = (xy[A[k]] + xy[B[k]]) / 2; d = np.hypot(*(M[:, None] - M[None]).transpose(2, 0, 1)); return k, float(d.max()), np.unravel_index(d.argmax(), d.shape)


if __name__ == '__main__':
    HP, SPT, D = sys.argv[1:4]; I = pd.read_csv(f'{D}/profile_hourly.csv.gz', index_col=0, parse_dates=True).index; P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = np.asarray(K.station_xy(S, N), float); g = lambda k: np.array([P[n][k][~P[n].index.duplicated()].reindex(I).values for n in N], float).T
    T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); V, U = np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd)); A, B = pairs(xy); v, ok, h, c = warm_sea(T, V, U, A, B, np.hypot(*(xy[A] - xy[B]).T)); o = []
    for i in range(len(I)): k, d, z = span(ok[i], xy, A, B); nm = lambda q: f'{N[h[i, k[q]]]}-{N[c[i, k[q]]]}'; o.append((int(v[i].sum()), len(k), round(d, 2), *([nm(z[0]), nm(z[1])] if z else ['', ''])))
    O = pd.DataFrame(o, columns=['n5', 'n', 'span', 'a', 'b'], index=pd.Index(I, name='t')); O.to_csv(f'{D}/pair_span.csv.gz'); print(len(O), '組のある時刻', int((O.n > 0).sum()), f' {SPAN:.0f} km 以上', int((O.span >= SPAN).sum()))
