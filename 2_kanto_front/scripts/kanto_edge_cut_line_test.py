"""試し(2026-12-30、ユーザーの指摘「No.1 の 2009-11-04 18時は、佐倉(13.5 ℃)と茂原(13.7 ℃)の間ではなく、千葉(17.3 ℃)と茂原の間を通ってほしい」)。採用していない。
見るもの: 線がまたぐ隣どうしの組(ドロネー、40 km以内)の気温差。小さい = 1 ℃未満の組をまたぐ割合、逆 = 暖気側の地点のほうが冷たい割合。
引き方:
  今 / 寄せる前 / 平均20      kanto_region_line_test.py・kanto_region_mean_test.py と同じ
  等温線(観測値)              10 kmでならす前の気温(地点では観測値のまま)の等温線から、F の合計が最大の1本を選び、線に沿って10 kmでならす
  平均20(観測値)              平均20 で、比べる気温を、ならす前の気温にし、線に沿って10 kmでならす
  組を通す                    F ≥ 1 の領域の中で、隣どうしの組を次々にまたぐ道のうち、Σ 道のり ÷ 温度傾度(またぐ組の気温差 ÷ 距離。暖気側がいつも同じ側)が最小のもの。組のどこを通るかは、組の上で F が最大の点。線に沿って10 kmでならす
  組を通す(端同じ)            両端を今の線の端にいちばん近い組にする
使い方: python3 kanto_edge_cut_line_test.py <hourly.pkl> <地点.csv> <data> <何時刻おきか> <監視局のキャッシュ.pkl> <出力.pkl>"""
import sys, pickle, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.spatial import Delaunay, cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import kanto_grid as K, kanto_front_line as FL, kanto_strong_lines as SL, kanto_region_line_test as RT, kanto_region_mean_test as RM, kanto_weighted_line_test as WL
FR = np.linspace(.1, .9, 17); GMIN = .1      # 温度傾度の下限(℃/10 km。0や逆向きの組も、大きな手間を払えばまたげる)


def edge_setup():
    """TR = 三角形ごとの辺の番号(RT.A, RT.B の順)、向き付きの移り変わり: 辺 e を(左 = 冷たい側の地点 c, 右 = 暖かい側 w)でまたぐ状態 = 2e(A が冷)か 2e+1(B が冷)"""
    global MV
    xy = RT.C['xy']; ED = {(a, b): k for k, (a, b) in enumerate(zip(RT.A, RT.B))}; sid = lambda c, w: 2 * ED[(c, w)] if (c, w) in ED else 2 * ED[(w, c)] + 1 if (w, c) in ED else None; MV = []
    for t in Delaunay(xy).simplices:
        q = [xy[v] for v in t]; s = np.sign((q[1][0] - q[0][0]) * (q[2][1] - q[0][1]) - (q[1][1] - q[0][1]) * (q[2][0] - q[0][0])); t = t if s > 0 else t[::-1]     # 左回り
        for k in range(3):
            a, b, c = (int(t[(k + m) % 3]) for m in range(3))     # 辺 ab から三角形に入る: 進む向きの左が a、右が b(左回りの三角形の内側へ)
            u = sid(a, b)
            for v in (sid(a, c), sid(c, b)):
                if u is not None and v is not None: MV.append((u, v))
    MV = np.array(sorted(set(MV)))


def cut(i, h_, on, ends=None):
    """領域 on の中で、隣どうしの組をまたいでいく道"""
    xy, T = RT.C['xy'], RT.C['T'][i]; a, b = xy[RT.A], xy[RT.B]; P = a[:, None] + (b - a)[:, None] * FR[None, :, None]; f = np.nan_to_num(h_(P.reshape(-1, 2)[:, ::-1]), nan=-9).reshape(P.shape[:2]); j = f.argmax(1); X = P[np.arange(len(a)), j]; ok = f.max(1) >= FL.FMIN; k = np.clip(np.round((X - [RT.x2[0], RT.y2[0]]) / RT.D2).astype(int), 0, [len(RT.x2) - 1, len(RT.y2) - 1]); ok &= on[k[:, 1], k[:, 0]] & np.isfinite(T[RT.A]) & np.isfinite(T[RT.B])
    g = (T[RT.B] - T[RT.A]) / RT.DS * 10; g = np.maximum(np.stack([g, -g], 1).ravel(), GMIN); n = 2 * len(a); X2 = np.repeat(X, 2, 0); o2 = np.repeat(ok, 2); m = MV[np.nan_to_num(o2[MV[:, 0]] & o2[MV[:, 1]])]
    if len(m) < 3: return None
    L = np.hypot(*(X2[m[:, 0]] - X2[m[:, 1]]).T); G = lambda w: coo_matrix((np.maximum(w, 1e-6), (m[:, 0], m[:, 1])), shape=(n, n)).tocsr(); W = G(L * (1 / g[m[:, 0]] + 1 / g[m[:, 1]]) / 2); v = np.unique(m)
    if ends is None:     # 領域の中で一番離れた2点に近い組(どちらの向きにも進めるので、両方の向きのうち手間の小さいほう)
        d = np.hypot(*(X2[v][:, None] - X2[v][None]).transpose(2, 0, 1)); p = np.unravel_index(d.argmax(), d.shape); e0, e1 = X2[v][p[0]], X2[v][p[1]]
    else: e0, e1 = ends
    best = (np.inf, None)
    for s, e in ((e0, e1), (e1, e0)):
        S, E = (v[np.hypot(*(X2[v] - q).T) <= np.hypot(*(X2[v] - q).T).min() + 1] for q in (s, e)); d, pr = dijkstra(W, indices=S, return_predecessors=True)
        for r in range(len(S)):
            z = E[d[r][E].argmin()]
            if d[r][z] < best[0]:
                o = [z]
                while pr[r][o[-1]] >= 0: o.append(pr[r][o[-1]])
                best = (d[r][z], X2[o[::-1]])
    q = best[1]
    if q is None or len(q) < 3: return None
    q = FL.resample(q); return line(q) if len(q) > 6 else None


def line(q): return FL.resample(np.c_[FL.along(q[:, 0], FL.SIG / FL.STEP), FL.along(q[:, 1], FL.SIG / FL.STEP)])


def lines(i):
    if RT.H[i] not in RT.PK: return None
    F, p, W = RM.fields(i); L = FL.lines(*F, 0, pick=RT.PK[RT.H[i]])
    if not L: return None
    m = L[0]; R = RT.region(p['H'], m['base']['xy'])
    if R is None: return None
    b = m['base']['xy']; best = lambda q: line(max(q, key=lambda x: x[0])[1]) if q else None; T0 = F[0]
    iso = [z for c in np.arange(np.ceil(np.nanmin(T0) / .5) * .5, np.nanmax(T0), .5) for z in RM.cand(i, p, T0 - c)]; m20 = RM.cand(i, p, WL.center(p['T'], W, (20,))); m20o = RM.cand(i, p, WL.center(p['T'], W, (20,)) - p['T'] + T0)
    return m, p, R[1], {'今': m['xy'], '寄せる前': b, '平均20': m20[0][1] if m20 else None, '等温線(観測値)': best(iso), '平均20(観測値)': best(m20o), '組を通す': cut(i, p['h'], R[1]), '組を通す(端同じ)': cut(i, p['h'], R[1], (b[0], b[-1]))}


def crossed(i, q, m):
    """またぐ組の (暖気側 − 寒気側 の気温差, 距離)"""
    s = SL.sides(RT.C['xy'], RT.A, RT.B, dict(xy=q, wn=FL.normal(q, m['base']['xy'], m['base']['wn']))); T = RT.C['T'][i]; v = (T[RT.A] - T[RT.B]) * s; k = (s != 0) & np.isfinite(v); return v[k], RT.DS[k], k


def one(i):
    r = lines(i)
    if r is None: return None
    m, p, on, Q = r; s = {}
    for k, q in Q.items():
        if q is None or len(q) < 5: s[k] = None; continue
        v, d, _ = crossed(i, q, m); s[k] = dict(RT.score(q, i, m, p), またぐ組=len(v), 気温差の平均=v.mean() if len(v) else np.nan, 傾度=(v / d * 10).mean() if len(v) else np.nan, 小さい=100 * np.mean(np.abs(v) < 1) if len(v) else np.nan, 逆=100 * np.mean(v < 0) if len(v) else np.nan)
    return RT.H[i], s, {k: None if q is None else q.astype(np.float32) for k, q in Q.items()}


if __name__ == '__main__':
    RT.setup(*sys.argv[1:4]); edge_setup(); H = RT.H; t0 = time.time(); _, RT.LW.AX, RT.AQ = pickle.load(open(sys.argv[5], 'rb')); I = sorted({j for i in range(1, len(H) - 1, int(sys.argv[4])) for j in (i, i + 1)})
    with Pool(4) as pool: R = [r for r in pool.imap(one, I, chunksize=6) if r]
    pickle.dump(R, open(sys.argv[6], 'wb')); ks = list(R[0][1]); X = {r[0]: r[2] for r in R}; h = pd.Timedelta('1h'); G = [r for r in R if all(r[1].values())]; o = {}; print(len(R), '時刻、比べられる', len(G), round(time.time() - t0), '秒')
    for k in ks:
        d = pd.DataFrame([g[1][k] for g in G]); a = np.array([FL.away(X[t - h][k], X[t][k]) for t in X if t - h in X and X[t][k] is not None and X[t - h][k] is not None]); o[k] = dict(線なし=100 * np.mean([r[1][k] is None for r in R]), **{n: np.mean([g[1][k][n] for g in G if all(np.isfinite(g[1][q][n]) for q in ks)]) for n in ('気温差', '風の差')}, **{n: d[n].mean() for n in ('またぐ組', '気温差の平均', '傾度', '小さい', '逆', '角度', '横切り', '頂上', '組5', 'F1')}, **{n: d[n].median() for n in ('曲がり', '長さ', '離れ')}, 動き1h=np.median(a), 飛び20=100 * (a > 20).mean())
    print(pd.DataFrame(o).round(2).to_string()); g = np.random.default_rng(1); day = np.array([str(r[0].date()) for r in G]); ix = [np.flatnonzero(day == x) for x in np.unique(day)]
    for k in ks[1:]:
        r_ = []
        for n in ('気温差', '風の差'): w = np.array([r[1][k][n] - r[1]['今'][n] for r in G]); b = [np.nanmean(w[np.concatenate([ix[q] for q in g.integers(0, len(ix), len(ix))])]) for _ in range(500)]; r_.append(f'{n} {np.nanmean(w):+.2f} [{np.percentile(b, 2.5):+.2f}〜{np.percentile(b, 97.5):+.2f}]')
        print(k, '− 今:', *r_)
