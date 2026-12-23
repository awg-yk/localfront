"""試し(2026-12-23 ユーザー「1.0 や1.5 と数値をずらす問題ではない。もっと別の指標で試す必要がある」)。風から作る指標を、気温だけで決めた前線の位置と比べる。
基準の線 = 真ん中の気温(前線ラインの両側20 km の平均)の等温線のうち、今の前線ラインから30 km 以内。風は使わずに引いた線。線に直角に −30〜+30 km(+ = 暖気側)の断面を10 km おきにとり、指標が示す前線の位置を探す。気温・風とも10 km の幅でならす。
  値   = 決まった値を横切るところ(基準の線に一番近いもの) / 段 = 指標が暖気側へ一番急に増えるところ / 峰 = 指標が一番大きいところ
  風の変わり目 = 風のベクトルの傾きの大きさ √(|∇U|²+|∇V|²) / 収束 = −(∂U/∂x+∂V/∂y) / 前線形成 = −(∂T/∂x_i)(∂T/∂x_j)(∂u_j/∂x_i)/|∇T|(風が等温線を押し縮める強さ) / 動いた距離 = 1時間ごとの風で3時間さかのぼった直線距離
比べる量: 見つからない% = 断面の端まで行っても変わり目がない / ずれ = 基準の線からの距離 / ぎざぎざ = 10 km となりの断面との位置の差 / 弱風・誤差 = 弱い風(2 m/s 未満)の向きをでたらめに変えたとき・すべての地点に誤差(0.7 m/s)を足したときの位置の動き
使い方: PYTHONPATH=.:<このフォルダ> python3 kanto_wind_index_test.py <hourly.pkl> <stations.csv> <data> <data/trial> <間引き>"""
import sys
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_front_line_mid as FL, kanto_middle_line as MD, kanto_wind_level_test as WL
from kanto_line_weight_test import raw
from kanto_profile_events import is_boso
H1 = pd.Timedelta('1h'); SS = np.arange(-30, 30.1, 2.5); fi = lambda Z: FL.RI(FL.AX, Z, bounds_error=False); gr = lambda Z: np.gradient(Z, K.DY, K.DX)
IDX = ['今: 成分1.0 m/s(値)', '成分(段)', '風速(段)', '動いた距離(段)', '風の変わり目(峰)', '収束(峰)', '前線形成(峰)']; KIND = '値段段段峰峰峰'
def fields(F, S, ty):
    """S = [(V, U)] を t−2, t−1, t の順に。指標の格子のリスト"""
    G = [[FL.smooth(K.interp(MD.xy, a, MD.mask), 10) for a in s] for s in S]; V, U = G[-1]; W = V if ty == '南' else -U; Uy, Ux = gr(U); Vy, Vx = gr(V); Ty, Tx = gr(F); g = np.hypot(Tx, Ty)
    x, y = K.GX.astype(float), K.GY.astype(float)
    for v, u in G[::-1]:
        q = np.stack([y, x], -1); a, b = (np.nan_to_num(RIe(Z)(q)) for Z in (u, v)); x, y = x - 3.6 * a, y - 3.6 * b
    return [W, W, np.hypot(U, V), np.where(np.isfinite(U), np.hypot(x - K.GX, y - K.GY), np.nan), np.sqrt(Ux ** 2 + Uy ** 2 + Vx ** 2 + Vy ** 2) * 100, -(Ux + Vy) * 100, -(Tx * Tx * Ux + Tx * Ty * (Vx + Uy) + Ty * Ty * Vy) / np.maximum(g, 1e-6) * 3.6]
def RIe(Z):
    m = np.isfinite(Z); i = cKDTree(np.c_[K.GX[m], K.GY[m]]).query(np.c_[K.GX.ravel(), K.GY.ravel()])[1]; return FL.RI(FL.AX, Z[m][i].reshape(Z.shape), bounds_error=False)   # 範囲の外は、一番近い格子の風で補う
def where(Z, P, kind):
    """断面の点 P(断面, 距離, xy) から前線の位置 [km]。見つからなければ欠測"""
    A = fi(Z)(P[..., ::-1]); o = np.full(len(A), np.nan)
    for i, a in enumerate(A):
        if np.isfinite(a).sum() < 13: continue
        if kind == '値':
            k = np.flatnonzero((a[:-1] < 1) & (a[1:] >= 1))
            if len(k): c = SS[k] + 2.5 * (1 - a[k]) / (a[k + 1] - a[k]); o[i] = c[np.argmin(abs(c))]
        else:
            b = np.gradient(a, 2.5) if kind == '段' else a; k = int(np.nanargmax(b)); ok = np.flatnonzero(np.isfinite(b))
            if ok[0] < k < ok[-1] and b[k] > 0: o[i] = SS[k]
    return o
def sections(t, ty):
    T = raw(t)[0]; S = [raw(t - h * H1)[1:] for h in (2, 1, 0)]; F, V, U = (K.interp(MD.xy, a, MD.mask) for a in (T, *S[2])); L = [m for m in FL.lines(F, V, U, MD.THR, types=ty) if not is_boso(m['xy'])]
    if not L or any(np.isnan(s[0]).all() for s in S): return None
    m = L[0]; Fs = FL.smooth(F, 10); at = lambda s: float(np.nanmean(fi(Fs)((m['xy'] + s * 20 * m['wn'])[:, ::-1]))); T0 = (at(-1) + at(1)) / 2; tr = cKDTree(m['xy']); C = []
    for p in FL.contourpy.contour_generator(K.GX[0], K.GY[:, 0], np.ma.masked_invalid(Fs)).lines(T0):
        q = FL.resample(p); C += [q[a:b] for a, b in FL.spans(tr.query(q)[0] <= 30) if b - a >= 13]
    if not C: return None
    gy, gx = gr(Fs); P, J = [], []
    for c, q in enumerate(C): q = q[::4]; n = np.c_[fi(gx)(q[:, ::-1]), fi(gy)(q[:, ::-1])]; n /= np.hypot(*n.T)[:, None]; P.append(q[:, None] + SS[None, :, None] * n[:, None]); J += [c] * len(q)
    return Fs, S, np.concatenate(P), np.array(J), m['ty'], m, T0
def one(z):
    t, ty = z; r = sections(t, ty)
    if r is None: return []
    F, S, P, J, ty, *_ = r; pos = lambda S: [where(Z, P, k) for Z, k in zip(fields(F, S, ty), KIND)]; B = pos(S); R = {}
    for md in ('dir', 'noise'): WL.MODE = md; R[md] = [pos(WL.shake(S, np.random.default_rng([t.year, t.month, t.day, t.hour, k]))) for k in range(3)]
    o = []; nb = J[1:] == J[:-1]
    for i, n in enumerate(IDX):
        b = B[i]; mv = {md: np.concatenate([abs(R[md][k][i] - b) for k in range(3)]) for md in R}; o.append(dict(t=t, ty=ty, n=n, miss=np.isnan(b), off=b, rough=abs(np.diff(b))[nb], **mv))
    return o
if __name__ == '__main__':
    MD.setup(*sys.argv[1:4]); X = pd.read_csv(f'{sys.argv[4]}/speed_spans.csv', parse_dates=['start', 'end']); H = [(t, e.ty) for e in X.itertuples() for t in pd.date_range(e.start, e.end, freq='h')][::int(sys.argv[5])]
    with Pool(4) as p: R = [r for o in p.imap_unordered(one, H, chunksize=4) for r in o]
    print('時刻', len(H), '使えた', len(R) // len(IDX)); f = lambda x: x[np.isfinite(x)]
    for g in ('全部', '南', '東'):
        o = []
        for n in IDX: Q = [r for r in R if r['n'] == n and g in ('全部', r['ty'])]; c = lambda k: np.concatenate([r[k] for r in Q]); u = f(c('off')); w, e, z = f(c('dir')), f(c('noise')), f(c('rough')); o.append({'指標': n, '見つからない%': c('miss').mean() * 100, 'ずれの偏り': np.median(u), 'ずれ中央': np.median(abs(u)), '10km以内%': (abs(c('off')) <= 10).mean() * 100, 'ぎざぎざ平均': z.mean(), '弱風平均': w.mean(), '弱風10km超%': (w > 10).mean() * 100, '誤差平均': e.mean(), '誤差10km超%': (e > 10).mean() * 100})
        print(g); print(pd.DataFrame(o).set_index('指標').round(1).to_string())
