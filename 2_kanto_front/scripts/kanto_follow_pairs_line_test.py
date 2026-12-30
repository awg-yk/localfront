"""試し(2026-12-30、ユーザー「F が大きい所はぶれないが、小さい所はぶれるので、ドロネー三角形の温度差の大きいほうに線を伸ばしてほしい」)。採用していない。
たどり方: 隣どうしの組(冷たい地点 c、暖かい地点 w)をまたいで三角形に入ったら、残りの地点 v と c・w の気温差を比べ、差の大きいほうの組をまたいで出る(v が c に近い気温なら v は寒気側、w に近ければ暖気側)。端は決めない。組のどこを通るかは、組の上で F が最大の点。最後に線に沿って10 kmでならす。
  たどる       F が最大の組から両側へ。またぐ組の上の F の最大が1未満になったら止める
  芯           真ん中は「平均20(観測値)」の線のうち、F が最大の所を含み、またぐ組がどれも5 ℃以上の区間(芯)。その両端から、気温差の大きいほうへたどる。止め方は同じ
  端を延ばす  「平均20(観測値)」の線はぜんぶ残し、両端だけ、最後にまたいだ組から気温差の大きいほうへたどって延ばす。止め方は同じ
  … 傾度     進路を、気温差ではなく温度傾度(気温差 ÷ 距離)の大きいほうで決める
  … 40km     40 km を超える組も止める所にする(海岸沿いの長い辺で切れてしまうので、線なしが多い)
比べる線: 今、平均20(観測値)(kanto_edge_cut_line_test.py)。50 km 未満は「線なし」。
使い方: python3 kanto_follow_pairs_line_test.py <hourly.pkl> <地点.csv> <data> <何時刻おきか> <監視局のキャッシュ.pkl> <出力.pkl>"""
import sys, pickle, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.spatial import Delaunay
import kanto_front_line as FL, kanto_region_line_test as RT, kanto_region_mean_test as RM, kanto_edge_cut_line_test as EC


def setup():
    global NB, PAIR, A, B, DS     # A, B, DS = たどるときの組(ドロネーの辺ぜんぶ。40 km を超えるものも含む)
    EC.edge_setup(); xy = RT.C['xy']; E = sorted({tuple(sorted((int(t[k]), int(t[(k + 1) % 3])))) for t in Delaunay(xy).simplices for k in range(3)}); A, B = np.array(E).T; DS = np.hypot(*(xy[A] - xy[B]).T); PAIR = {frozenset(e): k for k, e in enumerate(E)}; NB = {}
    for t in Delaunay(RT.C['xy']).simplices:
        for k in range(3): a, b, c = (int(t[(k + m) % 3]) for m in range(3)); NB.setdefault(frozenset((a, b)), []).append(c)


def on_pairs(h_):
    """組ごとの (F の最大, その点)"""
    xy = RT.C['xy']; a, b = xy[A], xy[B]; P = a[:, None] + (b - a)[:, None] * EC.FR[None, :, None]; f = np.nan_to_num(h_(P.reshape(-1, 2)[:, ::-1]), nan=-99).reshape(P.shape[:2]); j = f.argmax(1); return f.max(1), P[np.arange(len(a)), j]


def left(a, b, v):
    """a→b の左に v があるか"""
    xy = RT.C['xy']; return (xy[b][0] - xy[a][0]) * (xy[v][1] - xy[a][1]) - (xy[b][1] - xy[a][1]) * (xy[v][0] - xy[a][0]) > 0


GRAD = False     # True = 進路を、気温差ではなく温度傾度(気温差 ÷ 距離)の大きいほうで決める


def follow(c, w, v, T, ok, seen):
    """組 (c, w) から地点 v の側の三角形へ入ってたどる。返り値 = またいだ組の番号"""
    o = []
    while v is not None and np.isfinite(T[v]):
        dv, dc = (np.hypot(*(RT.C['xy'][v] - RT.C['xy'][x])) if GRAD else 1 for x in (w, c)); c2, w2 = (v, w) if (T[w] - T[v]) / dv >= (T[v] - T[c]) / dc else (c, v); e = frozenset((c2, w2)); k = PAIR.get(e)
        if k is None or k in seen or T[w2] <= T[c2] or not ok(k): break
        o.append(k); seen.add(k); r = c if c2 != c else w; n = [x for x in NB[e] if x != r]; c, w, v = c2, w2, (n[0] if n else None)
    return o


def grow(k0, T, ok):
    a, b = int(A[k0]), int(B[k0]); c, w = (a, b) if T[a] < T[b] else (b, a); seen = {k0}; r = [follow(c, w, v, T, ok, seen) for v in NB[frozenset((a, b))]]; r += [[]] * (2 - len(r)); return r[0][::-1], r[1]


def fin(q):
    if q is None or len(q) < 2: return None
    q = FL.resample(np.asarray(q, float)); 
    if len(q) < 7: return None
    q = EC.line(q); return q if np.hypot(*np.diff(q, axis=0).T).sum() >= FL.L_MIN else None


def crossings(q, T):
    """線 q が組をまたぐ順番 [(q の番号, 組, |気温差|)]"""
    xy = RT.C['xy']; a, d = xy[A], xy[B] - xy[A]; o = []
    for j in range(len(q) - 1):
        s = q[j + 1] - q[j]; den = d[:, 0] * s[1] - d[:, 1] * s[0]; r = q[j] - a
        with np.errstate(all='ignore'): u = (r[:, 0] * s[1] - r[:, 1] * s[0]) / den; t = (r[:, 0] * d[:, 1] - r[:, 1] * d[:, 0]) / den
        for k in np.flatnonzero((u > 0) & (u < 1) & (t >= 0) & (t < 1)): o.append((j + float(t[k]), int(k), abs(T[A[k]] - T[B[k]])))
    return sorted(o)


def hybrid(q, T, fm, X, h, ok, whole=False, need=True):     # need = 5 ℃以上の組がなければ使わない
    """芯(またぐ組がどれも5 ℃以上)+ 両端からたどる"""
    z = [c for c in crossings(q, T) if np.isfinite(c[2])]
    if not z: return None, None
    f = np.nan_to_num(h(q[:, ::-1]), nan=-9); g = [i for i, c in enumerate(z) if c[2] >= 5]
    if not g and need: return None, None
    i0 = max(g or range(len(z)), key=lambda i: f[int(z[i][0])]); a = b = i0
    while a - 1 >= 0 and z[a - 1][2] >= 5: a -= 1
    while b + 1 < len(z) and z[b + 1][2] >= 5: b += 1
    if whole: a, b = 0, len(z) - 1     # 線はぜんぶ残し、端だけ延ばす
    seen = {c[1] for c in z[a:b + 1]}; core = q[int(np.ceil(z[a][0])):int(z[b][0]) + 1]; e = []
    for i, d in ((a, -1), (b, 1)):
        k = z[i][1]; u, v = int(A[k]), int(B[k]); c, w = (u, v) if T[u] < T[v] else (v, u); j = int(z[i][0]); s = q[min(j + 1, len(q) - 1)] - q[j]; s = s * d; L = [x for x in NB[frozenset((u, v))] if np.dot(RT.C['xy'][x] - RT.C['xy'][[u, v]].mean(0), n_(u, v, s)) > 0]; e.append(follow(c, w, L[0], T, ok, seen) if L else [])
    if whole: core = q[0 if not e[0] else int(np.ceil(z[a][0])):len(q) if not e[1] else int(z[b][0]) + 1]     # 延ばさない端はそのまま
    return np.concatenate([X[e[0][::-1]].reshape(-1, 2), core, X[e[1]].reshape(-1, 2)]), core


def n_(u, v, s):
    d = RT.C['xy'][v] - RT.C['xy'][u]; n = np.array([-d[1], d[0]]); return n if np.dot(n, s) > 0 else -n


def lines(i):
    global GRAD
    r = EC.lines(i)
    if r is None: return None
    m, p, on, Q = r; T = RT.C['T'][i]; fm, X = on_pairs(p['h']); g = np.abs(T[A] - T[B]); k = np.clip(np.round((X - [RT.x2[0], RT.y2[0]]) / RT.D2).astype(int), 0, [len(RT.x2) - 1, len(RT.y2) - 1]); inn = on[k[:, 1], k[:, 0]] & np.isfinite(g); s = np.where(inn & (DS <= 40), fm, -9); k0 = int(s.argmax()); fa = lambda k: fm[k] >= FL.FMIN; f1 = lambda k: fa(k) and DS[k] <= 40; O = {'今': Q['今'], '平均20(観測値)': Q['平均20(観測値)']}
    for n, ok in (('たどる 40km', f1), ('たどる', fa)): a, b = grow(k0, T, ok); O[n] = fin(X[a + [k0] + b])
    q = O['平均20(観測値)']
    for n, ok in (('芯 40km', f1), ('芯', fa)): O[n] = None if q is None else fin(hybrid(q, T, fm, X, p['h'], ok)[0])
    O['端を延ばす'] = None if q is None else fin(hybrid(q, T, fm, X, p['h'], fa, True)[0]); GRAD = True; a, b = grow(k0, T, fa); O['たどる 傾度'] = fin(X[a + [k0] + b]); O['端 傾度'] = None if q is None else fin(hybrid(q, T, fm, X, p['h'], fa, True)[0]); GRAD = False; return m, p, on, O


def one(i):
    r = lines(i)
    if r is None: return None
    m, p, on, Q = r; s = {}
    for k, q in Q.items():
        if q is None or len(q) < 5: s[k] = None; continue
        v, d, _ = EC.crossed(i, q, m); f = np.nan_to_num(p['h'](q[:, ::-1]), nan=-9); s[k] = dict(RT.score(q, i, m, p), またぐ組=len(v), 気温差の平均=v.mean() if len(v) else np.nan, 小さい=100 * np.mean(v < 1) if len(v) else np.nan, F1の所=100 * np.mean(f >= 1))
    return RT.H[i], s, {k: None if q is None else q.astype(np.float32) for k, q in Q.items()}


if __name__ == '__main__':
    RT.setup(*sys.argv[1:4]); setup(); H = RT.H; t0 = time.time(); _, RT.LW.AX, RT.AQ = pickle.load(open(sys.argv[5], 'rb')); I = sorted({j for i in range(1, len(H) - 1, int(sys.argv[4])) for j in (i, i + 1)})
    with Pool(4) as pool: R = [r for r in pool.imap(one, I, chunksize=6) if r]
    pickle.dump(R, open(sys.argv[6], 'wb')); ks = list(R[0][1]); X = {r[0]: r[2] for r in R}; h = pd.Timedelta('1h'); G = [r for r in R if all(r[1].values())]; o = {}; print(len(R), '時刻、比べられる', len(G), round(time.time() - t0), '秒')
    for k in ks:
        d = pd.DataFrame([g[1][k] for g in G]); a = np.array([FL.away(X[t - h][k], X[t][k]) for t in X if t - h in X and X[t][k] is not None and X[t - h][k] is not None]); o[k] = dict(線なし=100 * np.mean([r[1][k] is None for r in R]), **{n: np.mean([g[1][k][n] for g in G if all(np.isfinite(g[1][q][n]) for q in ks)]) for n in ('気温差', '風の差')}, 小さい時刻=100 * (d['小さい'] > 0).mean(), **{n: d[n].mean() for n in ('またぐ組', '気温差の平均', '小さい', 'F1の所', '角度', '横切り', '頂上', '組5')}, **{n: d[n].median() for n in ('曲がり', '長さ', '離れ')}, 動き1h=np.median(a), 飛び20=100 * (a > 20).mean())
    print(pd.DataFrame(o).round(2).to_string()); g = np.random.default_rng(1); day = np.array([str(r[0].date()) for r in G]); ix = [np.flatnonzero(day == x) for x in np.unique(day)]
    for k in ks[1:]:
        r_ = []
        for n in ('気温差', '風の差'): w = np.array([r[1][k][n] - r[1]['今'][n] for r in G]); b = [np.nanmean(w[np.concatenate([ix[q] for q in g.integers(0, len(ix), len(ix))])]) for _ in range(500)]; r_.append(f'{n} {np.nanmean(w):+.2f} [{np.percentile(b, 2.5):+.2f}〜{np.percentile(b, 97.5):+.2f}]')
        print(k, '− 今:', *r_)
