"""試し(2026-12-30、ユーザー「手順3・4は別の方法を模索したい。F ≥ 1 の領域でどうやって線を引くか」)。採用していない。
領域 = 前線形成関数 F ≥ 1 の所(2 km の格子。20 km までの途切れはつなぐ)のうち、今の線がある領域。そこへ線を引く方法の比べ:
  今            等温線を1本選び、±10 km の中で F の重心へ寄せる(kanto_front_line.adjust)
  等温線だけ     寄せる前の等温線
  当てはめS     領域の格子を点、F を重みとみて、真ん中を通るなめらかな曲線を当てはめる(重み付きの主曲線 = 曲がった近似曲線。Hastie and Stuetzle 1989)。等温線も ±10 km も使わない。S = なめらかさ(ガウスの幅 km)
  道            領域の端から端まで(領域の中で一番離れた2点)、1 km 進む手間を 1/F とした、一番楽な道
  平均20         まわり 20 km の F 重み付き平均の気温と、実際の気温が同じ所(以前の試し kanto_weighted_line_test.py)
採点: 線を引くのに使わない大気汚染の監視局の、線の両側15 km の差(kanto_line_width_test.py と同じ)。
使い方: python3 kanto_region_line_test.py <hourly.pkl> <地点.csv> <data> <何時刻おきか> <監視局のキャッシュ.pkl> <出力.pkl> [aeros_load の出力.pkl ...](キャッシュがなければ作る)"""
import sys, os, pickle, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import ndimage as ND
from scipy.interpolate import RegularGridInterpolator as RI
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_front_line as FL, kanto_strong_lines as SL, kanto_path_line_test as PL, kanto_line_method_compare as MC, kanto_line_width_test as LW, kanto_shift_line_test as ST, kanto_weighted_line_test as WL
D2 = 2.0; x2 = np.arange(K.GX.min(), K.GX.max() + .1, D2); y2 = np.arange(K.GY.min(), K.GY.max() + .1, D2); X2, Y2 = np.meshgrid(x2, y2); val = PL.val
yy, xx = np.mgrid[-5:6, -5:6]; DISK = np.hypot(yy, xx) * D2 <= FL.HOLE / 2


def region(H, b):
    """今の線 b がある領域の (点, F)。領域ごとの F の合計が一番大きいものと同じか"""
    h = np.nan_to_num(RI(FL.AX, H, bounds_error=False)((Y2, X2)), nan=-9); on = h >= FL.FMIN; lab, n = ND.label(ND.binary_dilation(on, DISK)); lab = np.where(on, lab, 0)
    k = lab[np.clip(np.round((b[:, 1] - y2[0]) / D2).astype(int), 0, len(y2) - 1), np.clip(np.round((b[:, 0] - x2[0]) / D2).astype(int), 0, len(x2) - 1)]; k = k[k > 0]
    if not len(k): return None
    k = np.bincount(k).argmax(); tot = ND.sum(h, lab, range(1, n + 1)); return h, lab == k, k == tot.argmax() + 1


def fit(p, w, S, it=25):
    """重み付きの主曲線: 点を曲線に投影した長さ s ごとに、近くの点(幅 S km のガウス × F)の1次の回帰で曲線を引き直す"""
    c = np.average(p, axis=0, weights=w); u = np.linalg.eigh(np.cov((p - c).T, aweights=w))[1][:, -1]; s = (p - c) @ u; q = c + np.linspace(s.min(), s.max(), 60)[:, None] * u
    for k in range(it):
        q = FL.resample(q); a, d = q[:-1], np.diff(q, axis=0); L = np.hypot(*d.T); t = np.clip(((p[:, None] - a) * d).sum(2) / L ** 2, 0, 1); r = ((a + t[..., None] * d - p[:, None]) ** 2).sum(2); j = r.argmin(1); s = np.r_[0, np.cumsum(L)][j] + t[np.arange(len(p)), j] * L[j]; g = np.arange(s.min(), s.max() + .1, FL.STEP)
        W = w * np.exp(-.5 * ((g[:, None] - s) / S) ** 2); m0, m1, m2 = W.sum(1), (W * (s - g[:, None])).sum(1), (W * (s - g[:, None]) ** 2).sum(1); de = np.maximum(m0 * m2 - m1 ** 2, 1e-9)
        n = np.c_[tuple(((W @ p[:, i]) * m2 - ((W * (s - g[:, None])) @ p[:, i]) * m1) / de for i in (0, 1))]; done = len(n) == len(q) and np.abs(n - q).max() < .3; q = n
        if done: break
    return FL.resample(q)


NB = [(0, 1), (1, 0), (1, 1), (1, -1), (1, 2), (2, 1), (1, -2), (2, -1)]
def graph(on, f):
    id_ = np.full(on.shape, -1); id_[on] = np.arange(on.sum()); r, c, v = [], [], []
    for a, b in NB:
        i, j = np.nonzero(on); k, l = i + a, j + b; g = (k < on.shape[0]) & (l >= 0) & (l < on.shape[1]); i, j, k, l = i[g], j[g], k[g], l[g]; g = on[k, l]; i, j, k, l = i[g], j[g], k[g], l[g]; r.append(id_[i, j]); c.append(id_[k, l]); v.append(np.hypot(a, b) * D2 * (f[i, j] + f[k, l]) / 2)
    return coo_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(on.sum(),) * 2).tocsr()


def easy(h, on):
    """領域(途切れをつないだもの)の、一番離れた2点の間の、手間 1/F の合計が最小の道。線に沿って10 kmでならす"""
    z = ND.binary_closing(np.pad(on, 6), DISK)[6:-6, 6:-6] | on; lab, _ = ND.label(z, np.ones((3, 3))); z = lab == np.bincount(lab[on]).argmax(); p = np.c_[X2[z], Y2[z]]; G = graph(z, np.ones(z.shape)); a = 0
    for _ in range(4): d = dijkstra(G, directed=False, indices=a); d[~np.isfinite(d)] = -1; b, a = a, int(d.argmax())
    pr = dijkstra(graph(z, 1 / np.maximum(h, .5)), directed=False, indices=b, return_predecessors=True)[1]; o = [a]
    while pr[o[-1]] >= 0: o.append(pr[o[-1]])
    q = FL.resample(p[o]); return np.c_[FL.along(q[:, 0], FL.SIG / FL.STEP), FL.along(q[:, 1], FL.SIG / FL.STEP)] if len(q) > 6 else None


def score(q, i, m, p):
    n = FL.normal(q, m['base']['xy'], m['base']['wn']); gx, gy = K.gradients(p['T'])[2:]; a = np.degrees(np.arccos(np.clip(abs(n[:, 0] * val(gx, q) + n[:, 1] * val(gy, q)), 0, 1))); r = np.unwrap(np.arctan2(*np.gradient(q, axis=0).T[::-1])); s = np.arange(-25, 25.1, 1.)
    f = np.nan_to_num(RI(FL.AX, p['H'], bounds_error=False)((q[:, None] + s[None, :, None] * n[:, None]).reshape(-1, 2)[:, ::-1]), nan=-9).reshape(len(q), -1); weak = f.max(1) < 3; pk = abs(s[f.argmax(1)]); e = SL.sides(C['xy'], A, B, dict(xy=q, wn=n)); v = (C['T'][i][A] - C['T'][i][B]) * e / np.minimum(DS, 10) * 10; v = v[(e != 0) & np.isfinite(v)]
    return dict(zip(('気温差', '風の差'), LW.sides(q, n, AQ['T'][i], AQ['V'][i], AQ['U'][i])), 角度=np.nanmean(a), 横切り=np.nanmean(a > 20) * 100, 頂上=pk.mean(), 頂上弱=pk[weak].mean() if weak.any() else np.nan, 曲がり=np.degrees(abs(np.diff(r)).sum()) / FL.length(q) * 100, 長さ=FL.length(q), 組5=100. * bool(len(v) and v.max().round(3) >= 5), 交差=100. * ST.crossed(q), 離れ=FL.away(m['xy'], q), F1=np.mean(np.nan_to_num(p['h'](q[:, ::-1])) >= 1) * 100)


def draw(i):
    F = [K.interp(C['xy'], C[k][i], C['mask']) for k in 'TVU']; L = FL.lines(*F, 0, pick=PK[H[i]]) if H[i] in PK else None
    if not L: return None
    m, p = L[0], FL.prepare(*F); R = region(p['H'], m['base']['xy'])
    if R is None: return None
    h, on, big = R; pt, w = np.c_[X2[on], Y2[on]], h[on]; Q = {'今': m['xy'], '等温線だけ': m['base']['xy'], **{f'当てはめ{S}': fit(pt, w, S) for S in FITS}, '道': easy(h, on)}
    W = [x['xy'] for x in FL.trace(p, WL.center(p['T'], np.where(p['H'] >= FL.FMIN, p['H'], 0), (20,)), 0, FL.L_MIN, '南東', True)]; Q['平均20'] = min(W, key=lambda q: np.median(cKDTree(q).query(m['base']['xy'])[0]), default=None); return m, p, on, big, Q


FITS = (10, 15, 20)
def one(i):
    r = draw(i)
    if r is None: return None
    m, p, on, big, Q = r; return H[i], big, on.sum() * D2 ** 2, {k: None if q is None or len(q) < 5 else score(q, i, m, p) for k, q in Q.items()}, {k: None if q is None else q.astype(np.float32) for k, q in Q.items()}


def setup(HP, SPT, D):
    global C, H, PK, A, B, DS
    C = MC.load(HP, SPT, D); H = C['H']; PK = FL.picks(D); xy = C['xy']; A, B = np.triu_indices(len(xy), 1); k = SL.neighbours(xy); A, B = A[k], B[k]; DS = np.hypot(*(xy[A] - xy[B]).T); LW.H = H


if __name__ == '__main__':
    setup(*sys.argv[1:4]); step, CA, OUT = int(sys.argv[4]), sys.argv[5], sys.argv[6]; t0 = time.time()
    if not os.path.exists(CA):
        with Pool(3, maxtasksperchild=2) as p: a = p.map(LW.aeros, sys.argv[7:], chunksize=1)
        st = pd.concat([x[0] for x in a]); st = st[~st.index.duplicated(keep='last')]; pickle.dump((H, np.c_[(st.lon - 140) * K.KX, (st.lat - 36) * K.KY], {k: pd.concat([x[1][k] for x in a]).reindex(index=H, columns=st.index).values.astype(np.float32) for k in 'TUV'}), open(CA, 'wb')); print('監視局', len(st), round(time.time() - t0), '秒', flush=True)
    h_, LW.AX, AQ = pickle.load(open(CA, 'rb')); assert (h_ == H).all(); I = sorted({j for i in range(0, len(H) - 1, step) for j in (i, i + 1)})     # 続く2時刻ずつ
    with Pool(4) as p: R = [r for r in p.imap(one, I, chunksize=6) if r]
    pickle.dump(R, open(OUT, 'wb')); ks = list(R[0][3]); print(len(R), '時刻', round(time.time() - t0), '秒 今の線の領域が F の合計で一番大きい', f'{np.mean([r[1] for r in R]):.0%}', '領域の広さ中央 km2', np.median([r[2] for r in R])); X = {r[0]: r[4] for r in R}; h = pd.Timedelta('1h'); G = [r for r in R if all(r[3].values())]; o = {}
    ok = {n: [g for g in G if all(np.isfinite(g[3][k][n]) for k in ks)] for n in ('気温差', '風の差')}; print('全部で比べられる', len(G), {n: len(v) for n, v in ok.items()})
    for k in ks:
        d = pd.DataFrame([g[3][k] for g in G]); a = np.array([FL.away(X[t - h][k], X[t][k]) for t in X if t - h in X and X[t][k] is not None and X[t - h][k] is not None]); o[k] = dict(線なし=100 * np.mean([r[3][k] is None for r in R]), **{n: np.mean([g[3][k][n] for g in v]) for n, v in ok.items()}, **{n: d[n].mean() for n in ('角度', '横切り', '頂上', '頂上弱', '組5', '交差', 'F1')}, **{n: d[n].median() for n in ('曲がり', '長さ', '離れ')}, 長さ50未満=100 * (d.長さ < 50).mean(), 動き1h=np.median(a), 飛び20=100 * (a > 20).mean())
    print(pd.DataFrame(o).T.round(2).T.to_string())
