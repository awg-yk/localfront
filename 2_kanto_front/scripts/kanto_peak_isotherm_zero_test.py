"""試し(2026-12-30、ユーザー「温度傾度の極大値の気温線と 0 m/s の線の中間の線」)。採用していない。F は使わない。
0 m/s の線と 20 km 以内で 50 km 以上並ぶ等温線(0.5 ℃おき)のうち、温度傾度が一番大きい地点を通るもの(線の上の温度傾度の最大値が一番大きいもの)を選び、0 m/s の線との真ん中を通す。ほかの条件は kanto_two_line_test.py と同じ
使い方: python3 kanto_peak_isotherm_zero_test.py <hourly.pkl> <地点.csv> <data> <監視局のキャッシュ.pkl> <ridge0.pkl> <出力.pkl>"""
import sys, pickle, time
from functools import partial
from multiprocessing import Pool
import numpy as np, pandas as pd
import kanto_front_line as FL, kanto_region_line_test as RT, kanto_region_mean_test as RM, kanto_two_line_test as TL, kanto_ridge_zero_line_test as RZ


def cand(i):
    o = TL.cand(i, (0,))[1][0]
    if o:
        f = RM.fields(i)[1]['f']
        for m in o: g = np.nan_to_num(f.G(m['base']['xy'][:, ::-1])); m['top'] = float(g.max()); m['at'] = m['base']['xy'][int(g.argmax())]
    return i, o


if __name__ == '__main__':
    HP, SPT, DD, AP, RP, OUT = sys.argv[1:7]; t0 = time.time(); RT.setup(HP, SPT, DD); _, RT.LW.AX, RT.AQ = pickle.load(open(AP, 'rb')); J, P0 = pickle.load(open(RP, 'rb')); N = P0['今の線']; I = sorted({i for v in J.values() for i in v}); o = {}
    with Pool(4) as pool: C = dict(pool.imap(cand, I, chunksize=16))
    for v in J.values():
        for a, b in FL.chain([[(m['top'], m['xy']) for m in C[i]] for i in v]): o[v[a]] = C[v[a]][b]
    print('その時刻で最大の等温線がそのまま選ばれた割合', round(float(np.mean([o[i]['top'] >= max(m['top'] for m in C[i]) - 1e-9 for i in o])), 2)); P = {'今の線': N, '合計最大の等温線と0': P0['等温線と0'], '寄せた傾度の線と0': P0['寄せた傾度の線と0'], '極大の等温線と0': o, '極大の等温線だけ': {i: dict(m, xy=m['base']['xy']) for i, m in o.items()}}; pickle.dump((J, P), open(OUT, 'wb')); I3 = set(I[::3])
    with Pool(4) as pool: Z = pool.map(TL.rate, [(i, k, m, N[i]['xy'] if i in N else None) for k, q in P.items() for i, m in q.items() if i in I3], chunksize=32)
    X = pd.DataFrame([dict(z, i=i, k=k) for i, k, z in Z]); com = set.intersection(*(set(X.i[X.k == k]) for k in P)); c = ['気温差', '風の差', '角度', '曲がり', '長さ', '差のない組', '離れ']
    for nm, Y in (('全部', X), (f'共通 {len(com)}', X[X.i.isin(com)])): print(nm); print(Y.groupby('k')[c].mean().loc[list(P)].round(2).to_string())
    for k, q in P.items(): print(k, '時刻%', round(100 * len(q) / len(I), 1), '6時間以上', sum(RZ.six(q, v) for v in J.values()), '1時間の動き', np.median([FL.away(q[i]['xy'], q[i + 1]['xy']) for i in q if i + 1 in q]).round(1))
    print(round(time.time() - t0), '秒')
