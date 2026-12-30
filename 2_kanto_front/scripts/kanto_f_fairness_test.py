"""試し(2026-12-30、ユーザーの質問「補間で F が小さくなり、正当に評価されていないのでは」)。
強さの決まった人工の前線(まっすぐ、幅 5 km)を、向き・位置を変えて置き、60地点の値だけから今の方法で計算した F(しきい値を当てる値 h)を、本当の前線の上で読む。
使い方: python3 kanto_f_fairness_test.py <hourly.pkl> <地点.csv> <viewer>"""
import sys, warnings; warnings.filterwarnings('ignore'); sys.argv = [*sys.argv[:4], '-']
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_front_line as FL, kanto_step_field_test as Q
C = [(5, 1), (5, 2), (5, 3), (5, 5), (7, 5), (10, 5), (10, 15)]; W = 5.; kk = np.arctanh(.8)
true = lambda dT, dv, w=W: (dT / 2 * kk * 2 / w) * (dv / 2 * kk * 2 / w) * 360     # ℃/100 km/時


def one(a):
    th, c0, w = a; n = np.array([np.cos(th), np.sin(th)]); t = np.array([-n[1], n[0]]); s = np.tanh((Q.xy @ n - c0) / (w / 2 / kk)) / 2; l = np.arange(-150, 150, 4.); q = c0 * n + l[:, None] * t; o = []
    for dT, dv in C:
        F = [K.interp(Q.xy, v, Q.mask) for v in (10 + dT * s, -dv * s * n[1], -dv * s * n[0])]; o.append(FL.prepare(*F)['h'](q[:, ::-1]))
    d = np.sort(cKDTree(Q.xy).query(q, k=4)[0], 1).mean(1); r = np.c_[d, np.array(o).T]; r = r[np.isfinite(r).all(1)]; return np.c_[np.full(len(r), w), r]


if __name__ == '__main__':
    J = [(th, c, w) for w in (2., 5., 10.) for th in np.radians(np.arange(0, 360, 15)) for c in np.arange(-70, 60, 5.)]
    with Pool(4) as p: R = np.concatenate(p.map(one, J, chunksize=20))
    B = R[R[:, 0] == 5]; print('前線の上の点', len(B)); print(pd.DataFrame([[f'{a} ℃・{b} m/s', round(true(a, b)), *np.percentile(B[:, 2 + i], [10, 50, 90]).round(1), round((B[:, 2 + i] >= 1).mean() * 100)] for i, (a, b) in enumerate(C)], columns=['気温差・風の差', '本当のF', '10%', '中央', '90%', 'F≧1 の割合%']).to_string(index=False))
    i = 2 + C.index((5, 5)); d = B[:, 1]; print('近い4地点までの平均の距離ごとの F(5 ℃・5 m/s)'); print(pd.DataFrame(dict(d=pd.cut(d, [0, 12, 15, 18, 22, 40]), F=B[:, i])).groupby('d').F.describe(percentiles=[.1, .5, .9]).round(1)[['count', '10%', '50%', '90%']].to_string())
    print('本当の幅を変えたときの F の中央値(5 ℃・5 m/s): ', {w: (round(true(5, 5, w)), np.median(R[R[:, 0] == w][:, i]).round(1)) for w in (2., 5., 10.)}); x = R[R[:, 0] == 5]; print('気温差×風の差 で割った F は同じか', [np.round(np.median(x[:, 2 + k]) / (a * b), 3) for k, (a, b) in enumerate(C)])
