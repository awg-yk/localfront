"""試し(2026-12-30、ユーザーの案「気温差5 ℃以上のドロネー辺の上で、前線が通る点を物理的に決めて結ぶ」)。採用していない。
辺は寒気側 A → 暖気側 B(距離 L)。前線の位置 x(0 = A、1 = B)の決め方:
  真ん中   x = 0.5
  案A      x = c/(c+w)。c = A の風の B 向き成分、w = B の風の A 向き成分(負は 0)。どちらも 0 なら 0.5
  案B      A と B それぞれの側の気温の傾き(その地点を含み、相手を含まない三角形の平面の傾きの平均)を辺の方向へ延ばし、2本の直線が交わる点。0〜1 の外なら 0.5
  案C      辺をはさむ三角形2つの4地点を、平面をあてはめた気温の傾きの向きに並べ、気温・南風・東風(その時刻の全地点の標準偏差で割る)の群内平方和が最小の分け方。前線は、2群の間のすき間の真ん中を通り傾きに直角な線
  2群     全地点を暖気・寒気に分け(kanto_step_field_test.groups)、所属(0/1)を薄板スプラインで補間して 0.5 になる点
  補間の気温 薄板スプラインの気温が、A と B の平均になる点(複数なら真ん中に近い点)
  補間のF   薄板スプラインの場(ならしなし)で、辺の上の前線形成関数が最大の点
1 人工の前線: 向き・位置・曲がり・気団の中の傾き・風をランダムに変え、地点に誤差を入れる。位置と風の比は無関係に決める
2 測定局: 今の事例の時刻で、辺から PERP km 以内の大気汚染測定局の気温(癖を引く)を θ = (T − T_A)/(T_B − T_A) にし、θ > 0.5 なら暖気側とみなして、決めた点と合うか。2局以上ある辺では、合わない数が最小の位置(すき間の真ん中)を「測定局の位置」とする
3 つながり: 5 ℃以上の辺だけを三角形の中でつないだときの線
使い方: python3 kanto_edge_point_test.py <hourly.pkl> <地点.csv> <viewer> <出力.pkl> <aeros のフォルダ>"""
import sys, pickle, warnings; warnings.filterwarnings('ignore')
AE = sys.argv.pop(5)
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.spatial import Delaunay
from scipy.interpolate import RBFInterpolator
import kanto_grid as K, kanto_step_field_test as Q
xy, I, J = Q.xy, Q.I, Q.J; PERP = 5.; TRI = Delaunay(xy).simplices; ED = {(min(a, b), max(a, b)): k for k, (a, b) in enumerate(zip(I, J))}; ME = ['真ん中', '案A', '案B', '案C', '2群', '補間の気温', '補間のF']
TE = [[t for t in TRI if i in t and j in t] for i, j in zip(I, J)]; TP = [[t for t in TRI if i in t] for i in range(len(xy))]; X01 = np.linspace(0, 1, 41)


def plane(p, v): return np.linalg.lstsq(np.c_[p - p.mean(0), np.ones(len(p))], v, rcond=None)[0][:2]


def side_grad(a, b, T):
    g = [plane(xy[t], T[t]) for t in TP[a] if b not in t and np.isfinite(T[t]).all() and np.ptp(T[t]) < 5]; return np.mean(g, 0) if g else None


def points(T, V, U):
    """5 ℃以上の辺ごとに (辺の番号, A, B, 気温差, {決め方: x}, 案A の状態, 案B が交わったか)"""
    d = np.hypot(*(xy[I] - xy[J]).T); v = np.abs(T[I] - T[J]) / np.minimum(d, 10) * 10; E = np.flatnonzero(np.nan_to_num(v) >= 5); ok = np.isfinite(T) & np.isfinite(V) & np.isfinite(U); o = []
    if not len(E): return o
    g, _ = Q.groups(T, V, U); Z = np.c_[T, V, U]; sd = np.nanstd(Z[ok], 0); a = np.where(T[I[E]] < T[J[E]], I[E], J[E]); b = np.where(a == I[E], J[E], I[E]); ln = xy[a][:, None] + (xy[b] - xy[a])[:, None] * X01[None, :, None]; W = lambda q: RBFInterpolator(xy[ok], np.c_[Z, g][ok], kernel='thin_plate_spline', smoothing=K.SMOOTH)(q.reshape(-1, 2)).reshape(*q.shape[:2], 4); F0 = W(ln); h = 2.; DX = (W(ln + [h, 0]) - W(ln - [h, 0])) / 2 / h; DY = (W(ln + [0, h]) - W(ln - [0, h])) / 2 / h
    G = np.hypot(DX[..., 0], DY[..., 0]) + 1e-9; nx, ny = DX[..., 0] / G, DY[..., 0] / G; FF = -G * (nx * nx * DX[..., 2] + nx * ny * (DX[..., 1] + DY[..., 2]) + ny * ny * DY[..., 1])
    for k, (e, i, j) in enumerate(zip(E, a, b)):
        if not (ok[i] and ok[j]): continue
        L = d[e]; u = (xy[j] - xy[i]) / L; c, w = max(np.dot(u, (U[i], V[i])), 0), max(-np.dot(u, (U[j], V[j])), 0); x = {'真ん中': .5, '案A': c / (c + w) if c + w > 0 else .5}
        gc, gw = side_grad(i, j, T), side_grad(j, i, T); xb = np.nan
        if gc is not None and gw is not None and abs((gc - gw) @ u) > 1e-6: xb = (T[j] - T[i] - gw @ u * L) / ((gc - gw) @ u) / L     # T_A + gc s = T_B + gw (s − L)
        x['案B'] = xb if 0 <= xb <= 1 else .5; q = sorted({z for t in TE[e] for z in t if ok[z]}); n = plane(xy[q], T[q]); n = n / (np.hypot(*n) + 1e-9); p = xy[q] @ n; r = np.argsort(p); z = (Z[q] / sd)[r]; p = p[r]; s = [((z[:m] - z[:m].mean(0)) ** 2).sum() + ((z[m:] - z[m:].mean(0)) ** 2).sum() for m in range(1, len(q))]; m = int(np.argmin(s)); x['案C'] = float(np.clip(((p[m] + p[m + 1]) / 2 - xy[i] @ n) / (((xy[j] - xy[i]) @ n) or 1e-9), 0, 1))
        def cross(y, c0): f = y - c0; k_ = np.flatnonzero(f[:-1] * f[1:] <= 0); xx = [X01[m_] + (X01[1] * f[m_] / (f[m_] - f[m_ + 1]) if f[m_] != f[m_ + 1] else 0) for m_ in k_]; return min(xx, key=lambda q_: abs(q_ - .5)) if xx else .5
        x['2群'] = cross(F0[k, :, 3], .5) if g[i] != g[j] else .5; x['補間の気温'] = cross(F0[k, :, 0], (T[i] + T[j]) / 2); x['補間のF'] = X01[FF[k].argmax()]; o.append((e, i, j, T[j] - T[i], x, (c > 0) + 2 * (w > 0), 0 <= xb <= 1))
    return o


def fake(seed):
    r = np.random.default_rng(seed); o = []
    for _ in range(60):
        th = r.uniform(-np.pi, np.pi); n = np.array([np.cos(th), np.sin(th)]); t = np.array([-n[1], n[0]]); c0 = np.array([r.uniform(-40, 40), r.uniform(-60, 40)]); am, wl, ph = r.uniform(0, 12), r.uniform(80, 200), r.uniform(0, 2 * np.pi); S = lambda p: (p - c0) @ n - am * np.sin((p - c0) @ t / wl * 2 * np.pi + ph); wid = r.choice([2., 5., 10.]); f = lambda p: .5 + .5 * np.tanh(S(p) / (wid / 2 / np.arctanh(.8))); s = f(xy); dT = r.uniform(6, 12); gr = r.normal(0, .015, (2, 2)); T = dT * s + (1 - s) * (xy @ gr[0]) + s * (xy @ gr[1]) + r.normal(0, NOISE[0], len(xy)); uc, uw, ac, aw = r.uniform(0, 5), r.uniform(2, 11), r.uniform(-4, 4), r.uniform(-4, 4); wv = ((1 - s) * uc - s * uw)[:, None] * n + ((1 - s) * ac + s * aw)[:, None] * t + r.normal(0, NOISE[1], (len(xy), 2))
        for e, i, j, d, x, st, bx in points(T, wv[:, 1], wv[:, 0]):
            q = xy[i] + (xy[j] - xy[i]) * np.linspace(0, 1, 201)[:, None]; v = S(q)
            if v[0] < 0 < v[-1]: L = np.hypot(*(xy[j] - xy[i])); o.append((wid, st, bx, L, np.argmax(v > 0) / 200, *(x[m] for m in ME)))
    return o


def chain(E):
    """5 ℃以上の辺の集まり → (線の数, 一番長い線の長さ[辺の真ん中どうし]、三角形ごとの本数の内訳 1・2・3)"""
    s = set(E); mid = {e: (xy[I[e]] + xy[J[e]]) / 2 for e in s}; c = [0, 0, 0]; nb = {e: [] for e in s}
    for t in TRI:
        q = [ED.get((min(a, b), max(a, b))) for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2]))]; q = [z for z in q if z in s]
        if q: c[len(q) - 1] += 1
        if len(q) == 2: nb[q[0]].append(q[1]); nb[q[1]].append(q[0])
    seen, best, n = set(), 0., 0
    for e in sorted(s, key=lambda z: len(nb[z])):
        if e in seen: continue
        n += 1; L, p, k = 0., None, e
        while k is not None: seen.add(k); y = [z for z in nb[k] if z not in seen]; L += np.hypot(*(mid[y[0]] - mid[k])) if y else 0; k = y[0] if y else None
        best = max(best, L)
    return n, best, c


def year(a):
    y, L = a; D = pickle.load(open(f'{AE}/a{y}.pkl', 'rb')); X = D['TEMP']; G = D['st']; del D; X = ((X + X.shift(-1)) / 2); G = G[(G.alt.fillna(0) <= 200) & G.lat.notna()]; X = X[[c for c in X.columns if c in G.index]]; pa = np.c_[(G.lon[X.columns] - 140) * K.KX, (G.lat[X.columns] - 36) * K.KY]; ev = {t for _, t, _ in L}; IX = X.index[(X.index.month >= 11) | (X.index.month <= 3)]; far = np.array([t for t in IX if t not in ev and t in Q.P[Q.N[0]].index]); bt = far[np.random.default_rng(y).choice(len(far), 250, replace=False)]; A = Q.Data(pd.DatetimeIndex(sorted(set(bt) | ev))); R = []
    for t in bt:
        T = A.sel(t)[0]; ok = np.isfinite(T)
        if ok.sum() > 45: R.append(X.loc[t].values.astype(float) - RBFInterpolator(xy[ok], T[ok], kernel='thin_plate_spline', smoothing=K.SMOOTH)(pa))
    R = np.array(R); bias = np.nanmedian(R, 0); sd = np.nanmedian(np.abs(R - bias), 0) * 1.48; bias[~(sd < 1.5) | (np.isfinite(R).sum(0) < 50)] = np.nan; o, ch = [], []
    for ev_, t, line in L:
        T, V, U = A.sel(t); P = points(T, V, U); ch.append((ev_, t, *chain([p[0] for p in P])[:2], *chain([p[0] for p in P])[2]))
        if t not in X.index: continue
        x = X.loc[t].values.astype(float) - bias
        for e, i, j, dT, xm, st, bx in P:
            v = xy[j] - xy[i]; Ld = np.hypot(*v); u = v / Ld; q = pa - xy[i]; s = q @ u / Ld; k = np.flatnonzero((np.abs(q @ [-u[1], u[0]]) <= PERP) & (s > .08) & (s < .92) & np.isfinite(x))
            if not len(k): continue
            a_, b_, c_, d_ = line[:-1], line[1:], xy[i], xy[j]; cr = lambda o_, p_, q_: (p_[..., 0] - o_[..., 0]) * (q_[..., 1] - o_[..., 1]) - (p_[..., 1] - o_[..., 1]) * (q_[..., 0] - o_[..., 0]); f1, f2 = cr(a_, b_, c_), cr(a_, b_, d_); h = np.flatnonzero((f1 * f2 < 0) & (cr(c_, d_, a_) * cr(c_, d_, b_) < 0)); now = float((f1 / (f1 - f2))[h[0]]) if len(h) % 2 else np.nan
            o.append((ev_, t, e, Ld, dT, st, bx, s[k], (x[k] - T[i]) / dT, now, *(xm[m] for m in ME)))
    return o, ch


if __name__ == '__main__':
    print('=== 1 人工の前線: 辺の上の位置のずれ km(中央値 / 90%)')
    for NOISE in ((0., 0.), (.7, 1.)):
        with Pool(4) as p: R = np.array([r for o in p.map(fake, range(16)) for r in o])
        e = np.abs(R[:, 5:] - R[:, [4]]) * R[:, [3]]; print('誤差', NOISE, '辺', len(R), '案B が交わる', R[:, 2].mean().round(2)); print(pd.DataFrame({'全体': np.median(e, 0), '90%': np.percentile(e, 90, 0), **{f'幅{int(w)}': np.median(e[R[:, 0] == w], 0) for w in (2, 5, 10)}}, ME).round(1).T.to_string()); print('案A の比と本当の位置の相関', np.corrcoef(R[:, 4], R[:, 6])[0, 1].round(2), flush=True)
    L = Q.lines_now(); Y = {}
    for l in L: Y.setdefault(l[1].year - (l[1].month < 4), []).append(l)
    with Pool(3) as p: W = p.map(year, sorted(Y.items()), chunksize=1)
    pickle.dump((W, ME), open(Q.OUT, 'wb')); print('保存', sum(len(w[0]) for w in W))
