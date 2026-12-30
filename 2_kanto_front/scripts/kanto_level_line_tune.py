"""試し(2026-12-30、ユーザー「黒より黄緑が好き。ただ調整は必要」): 「等温線と風 1 m/s の線の中間」の線の調整。採用していない。
等温線の選び方: 極大 = 線の上の温度傾度の最大値 / 平均 = 線に沿った平均 / 合計 = 平均 × 長さ。型: 固定 = 線の向きで南風か東風かを決める / 自由 = 両方の成分を試す
使い方: python3 kanto_level_line_tune.py <hourly.pkl> <地点.csv> <data> <監視局のキャッシュ.pkl> <two.pkl> <出力.pkl>"""
import sys, pickle, time, json
from functools import partial
from multiprocessing import Pool
import numpy as np, pandas as pd
import kanto_front_line as FL, kanto_region_line_test as RT, kanto_two_line_test as TL, kanto_wind_level_line_test as WL, kanto_ridge_zero_line_test as RZ
WL.LV = (1,); SEL = {'極大': lambda m: m['top'], '平均': lambda m: m['G'], '合計': lambda m: m['G'] * m['len']}

if __name__ == '__main__':
    HP, SPT, DD, AP, TW, OUT = sys.argv[1:7]; t0 = time.time(); RT.setup(HP, SPT, DD); _, RT.LW.AX, RT.AQ = pickle.load(open(AP, 'rb')); J, P0 = pickle.load(open(TW, 'rb')); N = P0['今の線']; I = sorted({i for v in J.values() for i in v}); P = {'今の線': N}; un = {e['id'] for e in json.load(open('../viewer/events.json'))['events'] if e.get('un')}
    with Pool(4) as pool: C = {i: o[1] for i, o in pool.imap(partial(WL.cand, free=True), I, chunksize=16)}
    for fr in ('固定', '自由'):
        for k, w in SEL.items():
            o = P[f'{k}・{fr}'] = {}
            for v in J.values():
                Q = {i: [m for m in C[i] if m['fit'] or fr == '自由'] for i in v}
                for a, b in FL.chain([[(w(m), m['xy']) for m in Q[i]] for i in v]): o[v[a]] = Q[v[a]][b]
    pickle.dump((J, P), open(OUT, 'wb')); I4 = set(I[::5]); print(round(time.time() - t0), '秒', flush=True)
    with Pool(4) as pool: Z = pool.map(TL.rate, [(i, k, m, N[i]['xy'] if i in N else None) for k, q in P.items() for i, m in q.items() if i in I4], chunksize=32)
    X = pd.DataFrame([dict(z, i=i, k=k) for i, k, z in Z]); com = set.intersection(*(set(X.i[X.k == k]) for k in P)); c = ['気温差', '風の差', '角度', '曲がり', '長さ', '差のない組', '離れ']
    for nm, Y in (('全部', X), (f'共通 {len(com)}', X[X.i.isin(com)])): print(nm); print(Y.groupby('k')[c].mean().loc[list(P)].round(2).to_string())
    for k, q in P.items():
        s = [n for n, v in J.items() if RZ.six(q, v)]; mv = np.array([FL.away(q[i]['xy'], q[i + 1]['xy']) for i in q if i + 1 in q]); print(k, '時刻%', round(100 * len(q) / len(I), 1), '6時間以上', len(s), '確認済み', len([n for n in s if n not in un]), '1時間の動き', np.median(mv).round(1), '10 km超', (mv > 10).mean().round(2), '黒と20 km超', np.mean([FL.away(N[i]['xy'], q[i]['xy']) > 20 for i in q if i in N]).round(3))
    print(round(time.time() - t0), '秒')
