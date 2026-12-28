"""F値(前線形成関数)の重み付き平均の線(band_center)で、平均する範囲を 50 km から LG(20 km = アメダスの間隔とほぼ同じ)に狭めたもの(試し、2026-12-28。等温線から±1 ℃という幅は根拠が曖昧、それなら最初のF値の重み付き平均のほうがよい、F が 0 以上の小さい所で線が合っていない、というユーザーの指摘から)。
線 = 実際の気温が「まわりの、F値で重みを付けた平均の気温」と同じになる所。今の事例の期間の時刻ごとに、5 ℃以上の組と交わる線を候補にし、本番と同じ chain(続く時刻の離れ 20 km 以内、F の合計の和が最大)で1本選ぶ。
不採用の案(範囲に 20,50 を渡すと試せる): 20 km と 50 km(線の最低の長さと同じ)の2つの範囲の平均を、F値の重みごと足し合わせる(center)。近くの F値が強い所では 20 km の平均が効き、弱い所では広いほうが効いて、線が等温線に沿う。
出力: 線が残る時刻の数、続いた長さ、ビューアに重ねる線(viewer/path.json)。使い方: python3 kanto_weighted_line_test.py <hourly.pkl> <地点.csv> <data> <viewer> [範囲 km をコンマで。省けば 20]"""
import sys, json
import numpy as np, pandas as pd
from multiprocessing import Pool
import kanto_grid as K, kanto_front_line as FL, kanto_strong_lines as SL, kanto_line_method_compare as MC
from scipy.ndimage import gaussian_filter
LGS = (20,)             # 平均する範囲(ガウス、km)。20 = アメダスの間隔とほぼ同じ


def center(T, H, lgs=LGS):
    """T − T*。T* = 前線形成関数 H(正の所)で重みを付けた、まわりの気温の平均(範囲 lgs の重みを足し合わせる)"""
    w, t = np.nan_to_num(np.clip(H, 0, None)), np.nan_to_num(T); g = lambda A: sum(gaussian_filter(A, (l / K.DY, l / K.DX), mode='constant') for l in lgs); return T - g(w * t) / np.maximum(g(w), 1e-9)


def one(i):
    F, V, U = (K.interp(C['xy'], C[k][i], C['mask']) for k in 'TVU')
    if np.isnan(F).all() or np.isnan(V).all(): return []
    p = FL.prepare(F, V, U); o = []
    for m in FL.trace(p, center(p['T'], p['H'], G), 0, FL.L_MIN, '南東', True):
        s = SL.sides(C['xy'], A, B, m); d = (C['T'][i][A] - C['T'][i][B]) * s / np.minimum(DS, 10) * 10; k = (s != 0) & np.isfinite(d)
        if k.any() and d[k].max() >= SL.T_MIN: o.append((m['ff'] * m['len'], m['xy']))
    return o


if __name__ == '__main__':
    HP, SPT, D, VW = sys.argv[1:5]; G = tuple(float(x) for x in sys.argv[5].split(',')) if len(sys.argv) > 5 else LGS; C = MC.load(HP, SPT, D); H = C['H']; E = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end']); xy = C['xy']; A, B = np.triu_indices(len(xy), 1); k = SL.neighbours(xy); A, B = A[k], B[k]; DS = np.hypot(*(xy[A] - xy[B]).T)
    with Pool(4) as p: Q = dict(zip(H, p.map(one, range(len(H)), chunksize=20)))
    O, R = {}, []
    for e in E.itertuples():
        h = pd.date_range(e.start, e.end, freq='h'); c = FL.chain([Q[t] for t in h]); O.update({f'{h[a]:%Y-%m-%d %H:%M}': [[round((x / K.KX + 140 - 138) * 1000), round((y / K.KY + 36 - 34) * 1000)] for x, y in (lambda z: z[np.unique(np.r_[0:len(z):2, len(z) - 1])])(Q[h[a]][b][1])] for a, b in c}); R.append((e.event, len(h), len(c), c[-1][0] - c[0][0] + 1 if c else 0, sum(bool(Q[t]) for t in h)))
    R = pd.DataFrame(R, columns=['No', '時刻', '線のある時刻', '続いた長さ', '候補のある時刻']); print(R.sum().to_dict()); print('6時間以上続く事例', (R.続いた長さ >= 6).sum(), '/', len(R), ' 続かない事例', R.No[R.続いた長さ < 6].tolist())
    json.dump(O, open(f'{VW}/path.json', 'w'), separators=(',', ':'))
