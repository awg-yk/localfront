"""点検(2026-12-30、ユーザー「黒より黄緑が好き。ただ調整は必要」): 「等温線と風 1 m/s の線の中間」の線(kanto_wind_level_line_test.py)が引けない時刻の理由と、線が不安定な時刻の型を数える
使い方: python3 kanto_level_line_check.py <hourly.pkl> <地点.csv> <data> <level.pkl>"""
import sys, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.interpolate import RegularGridInterpolator as RI
import kanto_front_line as FL, kanto_region_line_test as RT, kanto_region_mean_test as RM, kanto_edge_cut_line_test as EC, kanto_zero_wind_mean_line_test as ZW, kanto_wind_level_line_test as WL
S = WL.S; WL.LV = (1,)


def why(i):
    """1 m/s の線と並ぶ部分ごとの (長さ, 型が合うか, 熊谷が寒気側か, 5 ℃以上の組をまたぐか)。30 km以上のもの"""
    F, p, _ = RM.fields(i); T = p['T']; f = p['f']; gx, gy = FL.K.gradients(T)[2:]; X, Y = (RI(FL.AX, a, bounds_error=False) for a in (gx, gy)); o = []
    for c in np.arange(np.ceil(np.nanmin(T) / .5) * .5, np.nanmax(T), .5):
        for q in FL.contour(T, float(c), 30, f):
            x, y = X(q[:, ::-1]), Y(q[:, ::-1]); d = np.gradient(q, axis=0); n = np.c_[-d[:, 1], d[:, 0]] / np.hypot(*d.T)[:, None]; n = n * np.sign(np.nansum(n[:, 0] * x + n[:, 1] * y)); pt = (q[:, None] + S[None, :, None] * n[:, None]).reshape(-1, 2)[:, ::-1]
            for ty, k in (('南', 'fv'), ('東', 'fu')):
                w = RI(FL.AX, p[k].W, bounds_error=False)(pt).reshape(len(q), -1) - 1; z = np.where((w[:, :-1] < 0) & (w[:, 1:] >= 0), S[:-1] - w[:, :-1] / np.where(w[:, 1:] == w[:, :-1], 1, w[:, 1:] - w[:, :-1]), np.nan); e = z[np.arange(len(q)), np.nan_to_num(abs(z), nan=99).argmin(1)]
                for a, b in FL.spans(FL.bridge(q, np.isfinite(e))):
                    if b - a < 5 or FL.length(q[a:b]) < 30: continue
                    u, m = q[a:b], n[a:b]; k_ = np.isfinite(e[a:b]); dd = np.interp(np.arange(b - a), np.flatnonzero(k_), e[a:b][k_]); r = ZW.move(u, m, dd / 2); v, D = EC.crossed(i, r, dict(base=dict(xy=u, wn=m)))[:2]; o.append((FL.length(u), (abs(m[:, 1]).mean() >= abs(m[:, 0]).mean()) == (ty == '南'), not FL.behind(f, u, m), bool(len(v) and (v / np.minimum(D, 10) * 10).max().round(3) >= 5)))
    if not o: return i, 'A 並ぶ所が30 kmもない'
    A = np.array(o); L = A[:, 0] >= 50; t, k, h = (A[:, j] > 0 for j in (1, 2, 3))
    return i, 'B 並ぶ所が50 km未満' if not L.any() else 'C 向きと風の成分が合わない' if not (L & t).any() else 'D 熊谷が暖気側' if not (L & t & k).any() else 'E 5 ℃以上の組と交わらない' if not (L & t & k & h).any() else 'F 隣の時刻と20 kmより離れる'


if __name__ == '__main__':
    HP, SPT, DD, LP = sys.argv[1:5]; RT.setup(HP, SPT, DD); J, P = pickle.load(open(LP, 'rb')); o, N = P['1 m/s'], P['今の線']; I = [i for v in J.values() for i in v]; miss = [i for i in I if i not in o]
    with Pool(4) as pool: W = dict(pool.imap(why, miss, chunksize=8))
    print('期間中', len(I), '引けない', len(miss)); print(pd.Series(W).value_counts().to_string()); ev = {i: n for n, v in J.items() for i in v}; g = pd.Series([ev[i] for i in miss]).value_counts(); print('引けない時刻のある事例', len(g), ' 半分以上引けない事例', sum(g.get(n, 0) >= len(v) / 2 for n, v in J.items()))
    s = lambda i: (o[i]['xy'], N[i]['xy']) if i in o and i in N else None; q = [(i, FL.away(N[i]['xy'], o[i]['xy']), FL.length(o[i]['xy']) - FL.length(N[i]['xy']), o[i]['ty']) for i in o if i in N]; q = pd.DataFrame(q, columns=['i', '離れ', '長さの差', '型']); print('黒との離れ 25,50,75,90,95%', np.percentile(q.離れ, [25, 50, 75, 90, 95]).round(1), ' 20 km超', (q.離れ > 20).mean().round(3)); print('黒より30 km以上短い', (q.長さの差 < -30).mean().round(2), ' 30 km以上長い', (q.長さの差 > 30).mean().round(2))
    dc, jp, ty = [], [], []
    for v in J.values():
        for a, b in zip(v[:-1], v[1:]):
            if a in o and b in o: dc.append(abs(o[a]['c'] - o[b]['c'])); jp.append(FL.away(o[a]['xy'], o[b]['xy'])); ty.append(o[a]['ty'] != o[b]['ty'])
    dc, jp, ty = map(np.array, (dc, jp, ty)); print('続く時刻', len(dc), ' 等温線の変わり方 0/0.5/1/1.5以上 ℃', [(dc == 0).mean().round(2), (dc == .5).mean().round(2), (dc == 1).mean().round(2), (dc >= 1.5).mean().round(2)], ' 動き10 km超', (jp > 10).mean().round(2), ' 15 km超', (jp > 15).mean().round(2), ' 型が変わる', ty.mean().round(3)); print('動きの中央(等温線の変化 0-0.5 / 1 / 1.5以上)', [np.median(jp[k]).round(1) for k in (dc <= .5, dc == 1, dc >= 1.5)])
    z = q.sort_values('離れ', ascending=False).head(400); z['No'] = z.i.map(ev); print('黒と大きく違う', [(int(r.No), f"{RT.H[int(r.i)]:%m-%d %H}", round(r.離れ)) for r in z.drop_duplicates('No').head(14).itertuples()]); print('事例ごとの離れの平均が大きい', q.assign(No=q.i.map(ev)).groupby('No').離れ.mean().sort_values(ascending=False).head(12).round(1).to_dict())
