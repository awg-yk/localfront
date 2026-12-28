"""試し(2026-12-28、ユーザーの希望「5 ℃以上の温度差がある所に前線ラインを引きたい」): 5 ℃以上の組も使う線の引き方。まだ採用していない。
  今の線: T* = 前線形成関数(正のところ)を重みにした平均の気温。前線形成関数 1 以上の所だけに引く。
  この線: T* = 前線形成関数の重みの平均と、5 ℃以上の隣どうしの組の「中間の気温」(組の中点に置く)の平均を、重みの合計を同じにして合わせたもの(幅は今と同じ LG = 50 km)。
          T = T* の線のうち、温度傾度がしきい値以上の部分が 50 km 以上続くところ(前線形成関数の大きさは問わない)。今の線と 20 km 以内に 25 km 以上並ぶ線だけを使い、なければ今の線。
  事例の選び方には使わない(選ばれた事例の中で、線の形だけを変える)。
使い方: python3 kanto_front_line_pairs.py <hourly.pkl> <stations.csv> <data> <出力 png> [時刻 ...]     時刻を省くと全事例の数の比べだけ
"""
import sys, pickle, numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
HP, SPT, D, OUT, *TS = sys.argv[1:]; sys.argv = ['x'] * 5 + ['D']     # kanto_pair5_test は、隣どうし(D)を引数で受け取る
import kanto_grid as K, kanto_front_line as FL, kanto_profile_runs as PR, kanto_pair5_test as Q
from kanto_common import load_stations
S = load_stations(SPT); TH = PR.threshold(D); X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); X = X[X.excluded.isna()]
W = pd.DatetimeIndex(TS) if TS else pd.DatetimeIndex(sorted({t for a, b in zip(X.start, X.end) for t in pd.date_range(a, b, freq='h')}))
P = pickle.load(open(HP, 'rb')); N = [n for n in S if n in P]; Z = {k: np.array([P[n][k][~P[n].index.duplicated()].reindex(W).values for n in N]).astype(float) for k in ('temp', 'ws', 'wd')}; del P
xy = K.station_xy(S, N); M = K.make_mask(xy); A, B = np.triu_indices(len(N), 1); _k = Q.pairs(xy); A, B = A[_k], B[_k]; DS = np.hypot(*(xy[A] - xy[B]).T); MID = (xy[A] + xy[B]) / 2; EA = (MID[:, 0] / K.KX + 140 >= 140.4) & (MID[:, 1] / K.KY + 36 >= 35.7)


def tstar(T, Ts, H, v):
    G = lambda z: gaussian_filter(z, (FL.LG / K.DY, FL.LG / K.DX), mode='constant'); w = np.nan_to_num(np.clip(H, 0, None)); k = v >= 5; n = d = 0
    for q, u in zip(MID[k], (T[A][k] + T[B][k]) / 2): e = np.exp(-((K.GX - q[0]) ** 2 + (K.GY - q[1]) ** 2) / (2 * FL.LG ** 2)); n, d = n + e * u, d + e
    c = max(k.sum(), 1) / max(w.sum(), 1e-9) * 2 * np.pi * FL.LG ** 2 / (K.DX * K.DY); return (G(w * np.nan_to_num(Ts)) * c + n) / np.maximum(G(w) * c + d, 1e-12)


def lines(T, F, V, U, cur):
    Ts, Vs, Us = (FL.smooth(q, FL.SIG) for q in (F, V, U)); v = np.abs(T[A] - T[B]) / np.minimum(DS, 10) * 10; Y = Ts - tstar(T, Ts, FL.frontogenesis(Ts, Vs, Us), v); f, fv = FL.Field(F, Y), FL.Field(Ts, Y); C = []; seen = []; o = []
    for p in FL.contour(Y, 0.0, FL.L_MIN, f):
        g = f.at(p)[0]; r = p[:, ::-1]; x, y = fv.nx(r), fv.ny(r); up = fv.wx(r) * x + fv.wy(r) * y > 0; d = np.gradient(p, axis=0); n = np.c_[-d[:, 1], d[:, 0]] / np.hypot(*d.T)[:, None]; n *= np.sign(np.nansum(n[:, 0] * x + n[:, 1] * y))
        C += [(p[i:j], n[i:j]) for i, j, _, _ in FL.parts(p, FL.bridge(p, up & (np.nan_to_num(g) >= TH)), np.zeros(len(p), bool), FL.L_MIN)]
    for p, n in sorted(C, key=lambda c: -FL.length(c[0])):
        o += [dict(xy=p[a:b], wn=n[a:b], len=FL.length(p[a:b])) for a, b in FL.apart(p, seen, FL.L_MIN) if not FL.behind(f, p[a:b], n[a:b])]
    if not cur: return []
    t = cKDTree(np.vstack([m['xy'] for m in cur])); return [m for m in o if FL.length(m['xy'][t.query(m['xy'])[0] <= FL.GAP]) >= FL.L_MIN / 2] or cur


def both(i):
    T, ws, wd = (Z[k][:, i] for k in ('temp', 'ws', 'wd')); r = np.radians(wd); F, V, U = (K.interp(xy, z, M) for z in (T, np.where(ws == 0, 0, -ws * np.cos(r)), np.where(ws == 0, 0, -ws * np.sin(r)))); cur = FL.lines(F, V, U, [TH], FL.L_MIN); return T, F, cur, lines(T, F, V, U, cur)


def stat(i):
    T, F, cur, new = both(i); v = np.abs(T[A] - T[B]) / np.minimum(DS, 10) * 10; q = v >= 5; o = []; pt = lambda L: np.vstack([m['xy'] for m in L]) if L else np.empty((0, 2))
    for L in (cur, new):
        c = np.zeros(len(A), bool)
        for m in L: c |= Q.sides(xy, A, B, m) != 0
        o.append(([(q & c).sum(), q.sum(), (q & c & EA).sum(), (q & EA).sum(), (c & np.isfinite(v)).sum(), len(L), sum(m['len'] for m in L), np.median(cKDTree(pt(new)).query(pt(cur))[0]) if cur else np.nan], pt(L)))
    return o


if __name__ == '__main__' and not TS:
    with Pool(4) as p: R = p.map(stat, range(len(W)), chunksize=16)
    ev = np.zeros(len(W), int)
    for e in X.itertuples(): ev[(W >= e.start) & (W <= e.end)] = e.event
    for j, nm in enumerate(('今の線', '新しい線')):
        a = np.array([x[j][0] for x in R], float); s = a.sum(0); mv = [np.median(cKDTree(R[i + 1][j][1]).query(R[i][j][1])[0]) for i in range(len(W) - 1) if ev[i] == ev[i + 1] and len(R[i][j][1]) and len(R[i + 1][j][1])]; la = np.array([x[j][1][:, 1].mean() / K.KY + 36 if len(x[j][1]) else np.nan for x in R])
        print(nm, len(W), f'5 ℃以上の組を通る {s[0] / s[1]:.3f} 東岸 {s[2] / s[3]:.3f} 通る組のうち5 ℃以上 {s[0] / s[4]:.3f} 線がある {np.mean(a[:, 5] > 0):.3f} 長さ {np.median(a[:, 6]):.0f} 今の線とのずれ {np.nanmedian(a[:, 7]):.1f}(90% {np.nanpercentile(a[:, 7], 90):.1f}) 1時間の動き {np.median(mv):.2f}(90% {np.percentile(mv, 90):.1f}) 緯度 {np.nanmedian(la):.2f}')
elif __name__ == '__main__':
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; import matplotlib.patheffects as pe
    plt.rcParams['font.family'] = 'IPAGothic'; n = len(W); c = min(n, 3); fig, axs = plt.subplots(-(-n // c), c, figsize=(5.2 * c, 5.6 * -(-n // c) + .7), squeeze=False); fig.subplots_adjust(.005, .06 if n > 3 else .1, .995, .95, .01, .09)
    for i, ax in enumerate(axs.flat):
        ax.axis('off')
        if i >= n: continue
        T, F, cur, new = both(i); v = np.abs(T[A] - T[B]) / np.minimum(DS, 10) * 10; lo, hi = np.nanpercentile(T, [2, 98]); ax.pcolormesh(K.GX, K.GY, np.ma.masked_invalid(F), cmap='RdYlBu_r', vmin=lo, vmax=hi, alpha=.5, shading='nearest')
        for a, b in zip(A[v >= 5], B[v >= 5]): ax.plot(*xy[[a, b]].T, color='#DC2626', lw=1.8, zorder=3)
        for m in new: ax.plot(*m['xy'].T, color='#15803D', lw=7, zorder=4, path_effects=[pe.Stroke(linewidth=9.5, foreground='w'), pe.Normal()])
        for m in cur: ax.plot(*m['xy'].T, color='k', lw=2.6, zorder=5)
        r = np.radians(Z['wd'][:, i]); w = Z['ws'][:, i]; ax.quiver(*xy.T, -w * np.sin(r), -w * np.cos(r), color='#12305C', scale=70, width=.005, zorder=6); ax.scatter(*xy.T, s=9, c='k', zorder=6)
        for s in ('北茨城', '大子'): j = N.index(s); ax.annotate(s, xy[j], (4, 6), textcoords='offset points', fontsize=11, zorder=7, path_effects=[pe.Stroke(linewidth=3, foreground='w'), pe.Normal()])
        e = X[(X.start <= W[i]) & (X.end >= W[i])].event.tolist(); ax.set_aspect('equal'); ax.set_xlim(K.GX.min() + 8, K.GX.max() + 14); ax.set_title(f"No.{e[0] if e else '-'}  {W[i]:%Y-%m-%d %H}時", fontsize=17)
    h = [plt.Line2D([], [], color='k', lw=2.6), plt.Line2D([], [], color='#15803D', lw=7), plt.Line2D([], [], color='#DC2626', lw=2)]; fig.legend(h, ['今の線', '新しい線(試し)', '5 ℃以上違う隣どうしの組'], loc='lower center', ncol=3, fontsize=17, frameon=False); fig.savefig(OUT, dpi=100, facecolor='white')
