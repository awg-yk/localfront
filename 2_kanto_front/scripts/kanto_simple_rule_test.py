"""試し(2026-12-30、ユーザー「①等温線に沿う ②風の境目の間を通る ③気温(温度傾度)の極大域を通る、を簡単なルールで。優先順位は①>②>③」)。採用していない。
前線ライン = 等温線そのもの(①)。何 ℃ にするかを、風の境目(南風か東風の成分が 1 m/s の線。暖気側で風が強くなる所だけ)の上で決める(②)
  急な所   風の境目の上で、温度傾度が一番大きい地点を通る等温線(③)。その等温線が使えなければ、次に大きい極大へ
  平均気温 風の境目の上の平均気温(温度傾度で重みを付ける)の等温線
  並ぶ10km・並ぶ20km 風の境目が ±10 km(±20 km)の中に50 km以上並ぶ等温線(0.5 ℃おき)のうち、線に沿った温度傾度の平均が一番大きいもの。中間は取らず、等温線そのもの
範囲・ほかの条件は今の線と同じ(並ぶ10kmだけは ±10 km): 等温線から ±20 km の中に風の境目がある所が 50 km以上続く(20 km までの途切れは可)、熊谷が寒気側、5 ℃以上の組と交わる、続く時刻の離れ20 km以内
使い方: python3 kanto_simple_rule_test.py <hourly.pkl> <地点.csv> <data> <監視局のキャッシュ.pkl> <along.pkl> <出力.pkl>"""
import sys, json, pickle, time
from functools import partial
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy.interpolate import RegularGridInterpolator as RI
import kanto_grid as K, kanto_front_line as FL, kanto_region_line_test as RT, kanto_region_mean_test as RM, kanto_two_line_test as TL, kanto_ridge_zero_line_test as RZ, kanto_edge_cut_line_test as EC, kanto_along_isotherm_test as AL, kanto_wind_level_line_test as WL, kanto_zero_wind_mean_line_test as ZW


def iso(i, p, X, Y, c, ty, W, at):
    """c ℃の等温線のうち、風の境目と並ぶ部分で、点 at に一番近いもの(20 km以内)。使えなければ None"""
    f = p['f']; best = None
    for q in FL.contour(p['T'], c, FL.L_MIN, f):
        if cKDTree(q).query(at)[0].min() > 20: continue
        x, y = X(q[:, ::-1]), Y(q[:, ::-1]); d = np.gradient(q, axis=0); n = np.c_[-d[:, 1], d[:, 0]] / np.hypot(*d.T)[:, None]; n = n * np.sign(np.nansum(n[:, 0] * x + n[:, 1] * y)); e = TL.border(q, n, W - 1, 0)
        for a, b in FL.spans(FL.bridge(q, np.isfinite(e))):
            if FL.length(q[a:b]) < FL.L_MIN or FL.behind(f, q[a:b], n[a:b]): continue
            r = float(cKDTree(q[a:b]).query(at)[0].min())
            if r <= 20 and (best is None or r < best[0]):
                m = dict(c=float(c), ty=ty, xy=q[a:b], base=dict(xy=q[a:b], wn=n[a:b])); v, D = EC.crossed(i, m['xy'], m)[:2]
                if len(v) and (v / np.minimum(D, 10) * 10).max().round(3) >= 5: best = r, m
    return best and best[1]


def beside(I, R):
    """風の境目が ±R km に並ぶ等温線の候補(WL.cand の、線を動かさない版)"""
    s, mv = WL.S, ZW.move; WL.LV = (1,); WL.S = np.arange(-R, R + .1, 1.); ZW.move = lambda u, m, d: u
    with Pool(4) as pool: o = {i: [dict(m, w=m['G']) for m in q[1]] for i, q in pool.imap(partial(WL.cand, free=True), I, chunksize=16)}
    WL.S, ZW.move = s, mv; return o


def cand(i):
    F, p, _ = RM.fields(i); T = p['T']; I = lambda a: RI(FL.AX, a, bounds_error=False); gx, gy = K.gradients(T)[2:]; X, Y, G, TT = I(gx), I(gy), I(np.hypot(*np.gradient(T, K.DY, K.DX))), I(T); o = {'急な所': [], '平均気温': []}
    for ty, k in (('南', 'fv'), ('東', 'fu')):
        W = p[k].W; wy, wx = map(I, np.gradient(W, K.DY, K.DX))
        for q in FL.contour(W, 1.0, 20, p['f']):
            r = q[:, ::-1]; g, t = G(r), TT(r); ok = np.isfinite(g) & np.isfinite(t) & (wx(r) * X(r) + wy(r) * Y(r) > 0)
            for a, b in FL.spans(FL.bridge(q, ok)):
                if b - a < 5: continue
                s = np.nan_to_num(np.where(ok[a:b], g[a:b], 0)); u = q[a:b]; tt = np.nan_to_num(t[a:b]); z = np.r_[-1, s, -1]; J = np.flatnonzero((z[1:-1] > z[:-2]) & (z[1:-1] >= z[2:]) & (s > 0))
                for j in sorted(J, key=lambda j: -s[j])[:4]:
                    m = iso(i, p, X, Y, tt[j], ty, W, u[j:j + 1])
                    if m: o['急な所'].append(dict(m, w=float(s[j]) * 100, at=u[j]))
                if FL.length(u) >= FL.L_MIN and s.sum() > 0:
                    m = iso(i, p, X, Y, float((s * tt).sum() / s.sum()), ty, W, u)
                    if m: o['平均気温'].append(dict(m, w=float(s[ok[a:b]].mean()) * 100))
    return i, o


if __name__ == '__main__':
    HP, SPT, DD, AP, TW, OUT = sys.argv[1:7]; t0 = time.time(); RT.setup(HP, SPT, DD); _, RT.LW.AX, RT.AQ = pickle.load(open(AP, 'rb')); J, P0 = pickle.load(open(TW, 'rb')); I = sorted({i for v in J.values() for i in v}); M = P0['今の線']; P = {'今の線': M, '中間の気温': P0['中間の気温']}
    B = {f'並ぶ{R}km': beside(I, R) for R in (10, 20)}; un = {e['id'] for e in json.load(open('../viewer/events.json'))['events'] if e.get('un')}
    with Pool(4) as pool:
        C = dict(pool.imap(cand, I, chunksize=16)); [C[i].update({k: q[i] for k, q in B.items()}) for i in I]; print(round(time.time() - t0), '秒', flush=True)
        for k in ('急な所', '平均気温', '並ぶ10km', '並ぶ20km'):
            o = P[k] = {}
            for v in J.values():
                for a, b in FL.chain([[(m['w'], m['xy']) for m in C[i][k]] for i in v]): o[v[a]] = C[v[a]][k][b]
        pickle.dump((J, P), open(OUT, 'wb')); I4 = set(I[::4]); Z = pool.map(TL.rate, [(i, k, m, M[i]['xy'] if i in M else None) for k, q in P.items() for i, m in q.items() if i in I4], chunksize=32); W = {(i, k): r for i, k, r in pool.map(AL.wdist, [(i, k, m) for k, q in P.items() for i, m in q.items() if i in I4], chunksize=32)}
    X = pd.DataFrame([dict(z, **W[i, k], i=i, k=k) for i, k, z in Z]); com = set.intersection(*(set(X.i[X.k == k]) for k in P)); c = ['角度', '横切り', '風線まで', '風の差', '気温差', '傾度', '差のない組', '組5', '曲がり', '長さ', '離れ']
    print('共通', len(com)); print(X[X.i.isin(com)].groupby('k')[c].mean().loc[list(P)].round(2).to_string())
    for k, q in P.items(): mv = np.array([FL.away(q[i]['xy'], q[i + 1]['xy']) for i in q if i + 1 in q]); print(k, '時刻%', round(100 * len(q) / len(I), 1), '6時間以上', sum(RZ.six(q, v) for v in J.values()), '確認済み', sum(RZ.six(q, v) for n, v in J.items() if n not in un), '1時間の動き', np.median(mv).round(1), '10 km超', (mv > 10).mean().round(2))
    print(round(time.time() - t0), '秒')
