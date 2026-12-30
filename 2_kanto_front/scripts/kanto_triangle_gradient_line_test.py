"""試し(2026-12-30、ユーザーの案「ドロネー三角形の気温差を温度傾度に直して、それが大きい所を通る線を、F ≥ 1 の領域に引く」)。採用していない。
三角形の温度傾度 GT = 3地点の気温を通る平面の傾き(℃/10 km。補間もならしもしない観測値そのもの)。辺が40 km以内の三角形だけ。F ≥ 1 の領域と採点は kanto_region_line_test.py と同じ。
  道GT        領域の端から端まで、1 km 進む手間を 1/GT とした一番楽な道(= GT の大きい所を通る線)。線に沿って10 kmでならす
  道GT 端同じ  両端を今の線の端にそろえた道(端の決め方の影響を除く)
  道F 端同じ   手間を 1/F にしたもの(比べる用)
  寄せGT      今の等温線を、±10 km の中で、F の代わりに GT の重心へ寄せる
  平均20 GT   まわり20 km の平均気温の線で、重みを F から GT に変える(F ≥ 1 の所だけ)。平均20 = 重み F
使い方: python3 kanto_triangle_gradient_line_test.py <hourly.pkl> <地点.csv> <data> <何時刻おきか> <監視局のキャッシュ.pkl> <出力.pkl>"""
import sys, pickle, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.spatial import Delaunay, cKDTree
from scipy.sparse.csgraph import dijkstra
import kanto_grid as K, kanto_front_line as FL, kanto_strong_lines as SL, kanto_region_line_test as RT, kanto_region_mean_test as RM, kanto_weighted_line_test as WL


def tri_setup():
    global TS, IN2, IN5, ED, AREA
    D = Delaunay(RT.C['xy']); xy = RT.C['xy']; TS = D.simplices; e = np.stack([np.hypot(*(xy[TS[:, a]] - xy[TS[:, b]]).T) for a, b in ((0, 1), (1, 2), (0, 2))], 1); ok = e.max(1) <= SL.DMAX; ED = e.mean(1); f = lambda X, Y: (lambda s: np.where((s >= 0) & ok[s], s, -1))(D.find_simplex(np.c_[X.ravel(), Y.ravel()])).reshape(X.shape); IN2, IN5 = f(RT.X2, RT.Y2), f(K.GX, K.GY)


def tri_grad(T):
    xy = RT.C['xy']; M = np.concatenate([xy[TS], np.ones((len(TS), 3, 1))], 2); c = np.linalg.solve(M, T[TS][..., None])[..., 0]; return np.hypot(c[:, 0], c[:, 1]) * 10


def on_grid(g, S): return np.where(S >= 0, g[S], np.nan)


def path(cost, z, a, b):
    """領域 z の中で、点 a から b まで手間 cost の合計が最小の道"""
    p = np.c_[RT.X2[z], RT.Y2[z]]; t = cKDTree(p); i, j = t.query(a)[1], t.query(b)[1]; pr = dijkstra(RT.graph(z, cost), directed=False, indices=i, return_predecessors=True)[1]; o = [j]
    while pr[o[-1]] >= 0: o.append(pr[o[-1]])
    if o[-1] != i or len(o) < 6: return None
    q = FL.resample(p[o]); return np.c_[FL.along(q[:, 0], FL.SIG / FL.STEP), FL.along(q[:, 1], FL.SIG / FL.STEP)] if len(q) > 6 else None


def draw(i):
    if RT.H[i] not in RT.PK: return None
    F, p, W = RM.fields(i); L = FL.lines(*F, 0, pick=RT.PK[RT.H[i]])
    if not L: return None
    m = L[0]; R = RT.region(p['H'], m['base']['xy'])
    if R is None: return None
    h, on, _ = R; g = tri_grad(RT.C['T'][i]); G2, G5 = np.nan_to_num(on_grid(g, IN2)), np.nan_to_num(on_grid(g, IN5)); z = RT.ND.binary_closing(np.pad(on, 6), RT.DISK)[6:-6, 6:-6] | on; lab, _ = RT.ND.label(z, np.ones((3, 3))); z = lab == np.bincount(lab[on]).argmax()
    p2 = np.c_[RT.X2[z], RT.Y2[z]]; A = RT.graph(z, np.ones(z.shape)); a = 0
    for _ in range(4): d = dijkstra(A, directed=False, indices=a); d[~np.isfinite(d)] = -1; b, a = a, int(d.argmax())
    e0, e1 = m['base']['xy'][0], m['base']['xy'][-1]; cg, cf = 1 / np.maximum(G2, .1), 1 / np.maximum(h, .5); near = lambda q: min((x[1] for x in q), key=lambda y: np.median(cKDTree(y).query(m['base']['xy'])[0]), default=None); WG = np.where(p['H'] >= FL.FMIN, G5, 0)
    Q = {'今': m['xy'], '道GT': path(cg, z, p2[a], p2[b]), '道GT 端同じ': path(cg, z, e0, e1), '道F 端同じ': path(cf, z, e0, e1), '寄せGT': FL.shift(m['base']['xy'], m['base']['wn'], np.where(p['H'] >= FL.FMIN, G5, 0)), '平均20': near(RM.cand(i, p, WL.center(p['T'], W, (20,)))), '平均20 GT': near(RM.cand(i, p, WL.center(p['T'], WG, (20,))))}
    return m, p, on, g, Q


def one(i):
    r = draw(i)
    if r is None: return None
    m, p, on, g, Q = r; s = {k: None if q is None or len(q) < 5 else RT.score(q, i, m, p) for k, q in Q.items()}; t = np.unique(IN2[on & (IN2 >= 0)])
    for k, q in Q.items():
        if s[k]: jx = np.clip(np.round((q - [RT.x2[0], RT.y2[0]]) / RT.D2).astype(int), 0, [len(RT.x2) - 1, len(RT.y2) - 1]); w = IN2[jx[:, 1], jx[:, 0]]; w = w[w >= 0]; s[k]['GT'] = np.nanmean(g[w]) if len(w) else np.nan; s[k]['辺'] = ED[w].mean() if len(w) else np.nan
    return RT.H[i], s, {k: None if q is None else q.astype(np.float32) for k, q in Q.items()}, (t, g[t])


if __name__ == '__main__':
    RT.setup(*sys.argv[1:4]); tri_setup(); H = RT.H; t0 = time.time(); _, RT.LW.AX, RT.AQ = pickle.load(open(sys.argv[5], 'rb')); I = sorted({j for i in range(3, len(H) - 1, int(sys.argv[4])) for j in (i, i + 1)})
    with Pool(4) as pool: R = [r for r in pool.imap(one, I, chunksize=6) if r]
    pickle.dump(R, open(sys.argv[6], 'wb')); ks = list(R[0][1]); X = {r[0]: r[2] for r in R}; h = pd.Timedelta('1h'); G = [r for r in R if all(r[1].values())]; o = {}; print(len(R), '時刻、比べられる', len(G), round(time.time() - t0), '秒')
    for k in ks:
        d = pd.DataFrame([g[1][k] for g in G]); a = np.array([FL.away(X[t - h][k], X[t][k]) for t in X if t - h in X and X[t][k] is not None and X[t - h][k] is not None]); o[k] = dict(線なし=100 * np.mean([r[1][k] is None for r in R]), **{n: np.mean([g[1][k][n] for g in G if all(np.isfinite(g[1][q][n]) for q in ks)]) for n in ('気温差', '風の差')}, **{n: d[n].mean() for n in ('角度', '横切り', '頂上', '組5', 'GT', '辺')}, **{n: d[n].median() for n in ('曲がり', '長さ', '離れ')}, 動き1h=np.median(a), 飛び20=100 * (a > 20).mean())
    print(pd.DataFrame(o).round(2).to_string()); g = np.random.default_rng(1); day = np.array([str(r[0].date()) for r in G]); ix = [np.flatnonzero(day == x) for x in np.unique(day)]
    for k in ks[1:]:
        r_ = []
        for n in ('気温差', '風の差'): w = np.array([r[1][k][n] - r[1]['今'][n] for r in G]); b = [np.nanmean(w[np.concatenate([ix[q] for q in g.integers(0, len(ix), len(ix))])]) for _ in range(500)]; r_.append(f'{n} {np.nanmean(w):+.2f} [{np.percentile(b, 2.5):+.2f}〜{np.percentile(b, 97.5):+.2f}]')
        print(k, '− 今:', *r_)
    t, v = np.concatenate([r[3][0] for r in R]), np.concatenate([r[3][1] for r in R]); print('領域の中の三角形: 辺の平均の長さ → 傾度の中央値 ℃/10 km'); print(pd.Series(v).groupby(pd.cut(ED[t], [0, 15, 20, 25, 30, 40])).agg(['median', 'size']).round(2).T.to_string())
