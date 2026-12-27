"""60地点の10分値を使って、温度傾度の地図を細かくできるかを調べる(試し、2026-12-27、ユーザーの案)。2023/24冬だけ。検出の条件には使わない。
方法1: 10分ごとに60地点の気温を補間した地図(時別値の間を埋める)。線の上の温度傾度が、正時と正時以外で違うかを見る
方法2(時間を距離に直す): 前線から NEAR km 以内の地点の、正時 t の前後 TW 分の10分値を、「前線が動いたぶん離れた場所の、時刻 t の気温」とみなして地点の間に足す。前線からの距離 s(暖かい側が正)は時別値の線で測り、速さ c = 前後の正時との s の変化。t+τ の値は、暖かい側へ c×τ ずらした所に置く。全地点の中央値の変化(日変化)を引く。ずらす距離が2 km 未満か15 km を超える値は使わない
確かめ: (a) 動く理想の前線(5℃/10 km)でどこまで戻るか (b) 実際の線の上と近くの最大の傾度、線をはさむ30 km の気温差 (c) 使わなかった地点を当てる: アメダスを1地点ずつ抜き(その地点から作った点も抜く)、線から15 km 以内の地点の気温の誤差 (d) 大気汚染の測定局(別の観測、癖を引く、2時間平均)の気温の誤差、線から15 km 以内
使い方: python3 kanto_time_space.py <10分値.pkl> <地点.csv> <event_exclusions.csv> <aeros 2023年度.pkl> <出力.csv> [前後の分 TW、既定30]"""
import sys, pickle
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.interpolate import RegularGridInterpolator as RI
import kanto_grid as K, kanto_front_line as FL
from kanto_common import load_stations
from kanto_gradient_network import on
AX = (K.GY[:, 0], K.GX[0]); H, M = pd.Timedelta('1h'), pd.Timedelta('10min'); NEAR = 30; TW = int(sys.argv[6]) if len(sys.argv) > 6 else 30


def grid(p, T): F = K.interp(p, T, mask); return F, K.gradients(F)[0]


def dist(L, p):
    o, w, b = np.full(len(p), np.nan), np.zeros((len(p), 2)), np.full(len(p), np.inf)
    for m in L:
        q, n = m['xy'], m['wn']; d = np.hypot(p[:, None, 0] - q[None, :, 0], p[:, None, 1] - q[None, :, 1]); j = d.argmin(1); r = d.min(1); k = (j > 1) & (j < len(q) - 2) & (r < b); o[k] = (r * np.sign(((p - q[j]) * n[j]).sum(1)))[k]; w[k], b[k] = n[j][k], r[k]
    return o, w


def virtual(t, s0, w, cb, cf, val):
    """足す点 (元の地点の番号, 位置, 気温)。val(t) = 時刻 t の60地点の気温"""
    T0 = val(t); I, P, V = [], [], []
    for a in range(-TW, TW + 1, 10):
        if a == 0: continue
        c = cf if a > 0 else cb; x = c * a / 60; T = val(t + pd.Timedelta(minutes=a)); T = T - np.nanmedian(T - T0); k = np.flatnonzero((np.abs(s0) <= NEAR) & (np.abs(x) >= 2) & (np.abs(x) <= 15) & (np.abs(c) < 40) & np.isfinite(T)); I.append(k); P.append(xy[k] + w[k] * x[k, None]); V.append(T[k])
    return np.concatenate(I), np.concatenate(P), np.concatenate(V)


def lines(t):
    g = lambda D: D.loc[t].values.astype(float); return FL.lines(*(K.interp(xy, g(D), mask) for D in (AT, AV, AU)), [13.0])


def job(e):
    o, r1, cv, av = [], [], [], []; val = lambda t: AT.loc[t].values.astype(float); I = [t for t in pd.date_range(e[1], e[2], freq='h') if t - H in AT.index and t + H in AT.index]; L = {t: lines(t) for t in pd.date_range(e[1] - H, e[2] + H, freq='h') if t in AT.index}
    for t in I:
        if not L[t]: continue
        q, n = (np.concatenate([m[k] for m in L[t]]) for k in ('xy', 'wn')); T0 = val(t); r1.append((e[0], 0, on(grid(xy, T0), q, n)[1]))
        for a in (10, 20, 30, 40, 50):
            z = lines(t + a * M / 10)
            if z: r1.append((e[0], a, on(grid(xy, val(t + a * M / 10)), *(np.concatenate([m[k] for m in z]) for k in ('xy', 'wn')))[1]))
        s, w = dist(L[t], xy); cb, cf = s - dist(L[t - H], xy)[0] if L.get(t - H) else s * np.nan, dist(L[t + H], xy)[0] - s if L.get(t + H) else s * np.nan; i, p, v = virtual(t, s, w, cb, cf, val)
        if len(v) < 5: continue
        A, B = grid(xy, T0), grid(np.r_[xy, p], np.r_[T0, v]); o.append((e[0], t, len(v), np.nanmedian(np.abs(cf)), *on(A, q, n), *on(B, q, n)))
        for k in np.flatnonzero((np.abs(s) <= 15) & np.isfinite(T0)):
            u = np.arange(len(xy)) != k; j = i != k; a, b = (RI(AX, F, bounds_error=False)(xy[k][None, ::-1])[0] for F in (K.interp(xy[u], T0[u], mask), K.interp(np.r_[xy[u], p[j]], np.r_[T0[u], v[j]], mask))); d = np.hypot(*(p[j] - xy[k]).T).min() if j.any() else 99; cv.append((e[0], t, k, s[k], d, a - T0[k], b - T0[k]))
        if t in X.index:
            x = X.loc[t].values.astype(float) - bias; f = lambda F: RI(AX, F, bounds_error=False)(pa[:, ::-1]); sa = dist(L[t], pa)[0]; a, b = f(A[0]) - x, f(B[0]) - x
            for k in np.flatnonzero((np.abs(sa) <= 15) & np.isfinite(a) & np.isfinite(b)): av.append((e[0], t, k, sa[k], np.hypot(*(p - pa[k]).T).min(), a[k], b[k]))
    return o, r1, cv, av


def ideal(c, DT=5, W=10):
    R = []
    for th in np.radians(np.arange(0, 180, 30)):
        n = np.array([np.cos(th), np.sin(th)])
        for x0 in np.arange(-60, 61, 15):
            t0 = pd.Timestamp('2024-01-01'); val = lambda t: 5 + DT * np.clip((xy @ n - x0 + c * ((t - t0) / H)) / W + .5, 0, 1); s = xy @ n - x0; l = np.arange(-150, 150, 2.5); q = x0 * n + l[:, None] * np.array([-n[1], n[0]]); k = np.isfinite(RI(AX, np.where(mask, 1., np.nan), bounds_error=False)(q[:, ::-1])); q = q[k]
            if k.sum() * 2.5 < 60 or min((s > 10).sum(), (s < -10).sum()) < 8: continue
            i, p, v = virtual(t0, s, np.tile(n, (len(s), 1)), np.full(len(s), c), np.full(len(s), c), val); N = np.tile(n, (len(q), 1)); R.append(on(grid(xy, val(t0)), q, N)[:2] + on(grid(np.r_[xy, p], np.r_[val(t0), v]), q, N)[:2])
    return np.median(R, axis=0).round(1).tolist()


if __name__ == '__main__':
    A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); N = [n for n in S if n in A]; xy = K.station_xy(S, N); mask = K.make_mask(xy); g = lambda c: pd.DataFrame({n: A[n][c] for n in N}); AT, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); AV, AU = ((-ws * f(wd)).mask(ws == 0, 0.0) for f in (np.cos, np.sin))
    Q = pd.read_pickle(sys.argv[4]); G = Q['st']; G = G[G.alt.fillna(0) <= 200]; X = Q['TEMP']; X = ((X + X.shift(-1)) / 2)[[c for c in X.columns if c in G.index and np.isfinite(G.lat[c])]]; pa = np.c_[(G.lon[X.columns] - 140) * K.KX, (G.lat[X.columns] - 36) * K.KY]
    E = pd.read_csv(sys.argv[3], parse_dates=['start', 'end']); E = E[(E.event <= 300) & E.excluded.isna() & (E.start >= '2023-11-01') & (E.start < '2024-04-01')]; I = X.index.intersection(AT.index); z = np.zeros(len(I), bool)
    for e in E.itertuples(): z |= (I >= e.start) & (I <= e.end)
    D = np.array([X.loc[t].values.astype(float) - RI(AX, K.interp(xy, AT.loc[t].values.astype(float), mask), bounds_error=False)(pa[:, ::-1]) for t in I[np.random.default_rng(0).choice(np.flatnonzero(~z), 300, replace=False)]]); bias = np.nanmedian(D, axis=0); sd = np.nanmedian(np.abs(D - bias), axis=0) * 1.48; bias[~(sd < 1.5)] = np.nan
    for c in (2.5, 5, 10, 20): print(f'(a) 理想の前線 {c} km/h: [線の上, 近くの最大] アメダスだけ → 足した後 [℃/100 km]', ideal(c), flush=True)
    with Pool(2) as pool: R = pool.map(job, [(e.event, e.start, e.end) for e in E.itertuples()], chunksize=1)
    o, r1, cv, av = (pd.DataFrame(sum([r[i] for r in R], [])) for i in range(4)); r1.columns = ['e', 'min', 'g']; m = r1.groupby(['e', 'min']).g.median().unstack(); print('方法1 近くの最大の傾度、事例の中央値: 分ごと', m.median().round(1).to_dict(), '事例', len(m))
    o.columns = ['e', 't', 'n', 'c', 'on0', 'mx0', 'd0', 'on1', 'mx1', 'd1']; o.to_csv(sys.argv[5], index=False); print('(b) 時刻', len(o), '事例', o.e.nunique(), '足した点の数 中央値', o.n.median(), o.groupby('e')[['on0', 'on1', 'mx0', 'mx1', 'd0', 'd1']].median().median().round(1).to_dict())
    for nm, q in (('(c) 抜いたアメダス', cv), ('(d) 測定局', av)):
        q.columns = ['e', 't', 'k', 's', 'near', 'a', 'b']
        for h, z in (('線から15 km 以内', q), ('線から15 km 以内で、足した点が5 km 以内', q[q.near <= 5])):
            r = z.groupby('e')[['a', 'b']].agg(lambda x: np.sqrt((x ** 2).mean())); rng = np.random.default_rng(1); sq = z.assign(a=z.a ** 2, b=z.b ** 2, n=1).groupby('e')[['a', 'b', 'n']].sum().values; bs = [(lambda w: np.sqrt(w[1] / w[2]) - np.sqrt(w[0] / w[2]))(sq[rng.integers(len(sq), size=len(sq))].sum(0)) for _ in range(2000)]
            print(f'{nm} {h}: 点 {len(z)} 誤差(RMSE) {np.sqrt((z.a ** 2).mean()):.2f} → {np.sqrt((z.b ** 2).mean()):.2f} ℃、差の95% {np.percentile(bs, 2.5):+.2f}〜{np.percentile(bs, 97.5):+.2f}  良くなった事例 {(r.b < r.a).sum()}/{len(r)}  絶対値の中央値 {z.a.abs().median():.2f} → {z.b.abs().median():.2f}')
