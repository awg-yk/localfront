"""試し(2026-12-30、ユーザー「F はいったん忘れて、東西・南北成分の 0 m/s の線の波と、等温線の波だけで決めたい」)。採用していない。線を決めるのに F は使わない(点数の計算にだけ使う)。
0.5 ℃おきの等温線ごとに、断面(±20 km)の中で風の成分(線の暖気側が南北寄り = 南風、東西寄り = 東風。10 km でならした風)が寒気側で負・暖気側で正に変わる所を探し、それが 50 km 以上続く部分(20 km までの途切れは可)を残す
  = 2本の線が 20 km 以内で並んで走る所だけ。熊谷が暖気側に入る線は除き、5 ℃以上の組を1つ以上またぐものだけ。線は2本の真ん中(線に沿って10 kmでならす)。続く時刻は 20 km 以内でつなぐ(FL.chain)
等温線の選び方: 傾度 = 温度傾度の合計(平均 × 長さ)が最大 / 長さ = 並んで走る長さが最大 / 近さ = Σ(20 km − 2本の離れ)が最大。風の境: 0 = 0 m/s / 中 = 断面の両端の風の中間の値
使い方: python3 kanto_two_line_test.py <hourly.pkl> <地点.csv> <data> <viewer> <監視局のキャッシュ.pkl> <出力.pkl>"""
import sys, json, pickle, time
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.interpolate import RegularGridInterpolator as RI
import kanto_front_line as FL, kanto_region_line_test as RT, kanto_region_mean_test as RM, kanto_edge_cut_line_test as EC, kanto_zero_wind_mean_line_test as ZW
R, S = ZW.R, ZW.S
SEL = {'傾度': lambda m: m['G'] * m['len'], '長さ': lambda m: m['len'], '近さ': lambda m: (R - abs(m['d'])).mean() * m['len']}


def border(q, n, W, mid):
    """点ごとの、等温線から風の境までの距離(km、暖気側が正。なければ NaN)"""
    w = RI(FL.AX, W, bounds_error=False)((q[:, None] + S[None, :, None] * n[:, None]).reshape(-1, 2)[:, ::-1]).reshape(len(q), -1)
    if mid:
        f = np.isfinite(w); a, b = f.argmax(1), len(S) - 1 - f[:, ::-1].argmax(1); k = np.arange(len(q)); x, y = w[k, a], w[k, b]; w = w - ((x + y) / 2)[:, None]; w[~((b - a >= 20) & (y > x))] = np.nan
    x = np.where((w[:, :-1] < 0) & (w[:, 1:] >= 0), S[:-1] - w[:, :-1] / np.where(w[:, 1:] == w[:, :-1], 1, w[:, 1:] - w[:, :-1]), np.nan); j = np.nan_to_num(abs(x), nan=99).argmin(1); return x[np.arange(len(q)), j]


def cand(i, modes=(0, 1)):
    F, p, _ = RM.fields(i); T = p['T']; f = p['f']; gx, gy = FL.K.gradients(T)[2:]; X, Y = (RI(FL.AX, a, bounds_error=False) for a in (gx, gy)); o = {k: [] for k in modes}
    for c in np.arange(np.ceil(np.nanmin(T) / .5) * .5, np.nanmax(T), .5):
        for q in FL.contour(T, float(c), FL.L_MIN, f):
            x, y = X(q[:, ::-1]), Y(q[:, ::-1]); d = np.gradient(q, axis=0); n = np.c_[-d[:, 1], d[:, 0]] / np.hypot(*d.T)[:, None]; n = n * np.sign(np.nansum(n[:, 0] * x + n[:, 1] * y))
            for mid in o:
                V, E = border(q, n, p['fv'].W, mid), border(q, n, p['fu'].W, mid)
                for ty, e in (('南', V), ('東', E)):
                    for a, b in FL.spans(FL.bridge(q, np.isfinite(e))):
                        if FL.length(q[a:b]) < FL.L_MIN: continue
                        u, m = q[a:b], n[a:b]
                        if (abs(m[:, 1]).mean() >= abs(m[:, 0]).mean()) != (ty == '南') or FL.behind(f, u, m): continue
                        k = np.isfinite(e[a:b]); dd = np.interp(np.arange(b - a), np.flatnonzero(k), e[a:b][k]); z = ZW.move(u, m, dd / 2); M = dict(c=float(c), ty=ty, d=dd, base=dict(xy=u, wn=m), xy=z, len=FL.length(u), G=float(np.nanmean(f.G(u[:, ::-1]))))
                        v = EC.crossed(i, z, M)[0]; D = EC.crossed(i, z, M)[1]
                        if len(v) and (v / np.minimum(D, 10) * 10).max().round(3) >= 5: o[mid].append(M)
    return i, o


def rate(a):
    i, k, m, cur = a; F, p, _ = RM.fields(i); m = dict(m, base=m['base']); r = dict(m, xy=cur if cur is not None else m['xy']); v = EC.crossed(i, m['xy'], m)[0]; return i, k, dict(RT.score(m['xy'], i, r, p), 差のない組=100. * bool(len(v) and (v < 1).any()))


def now(i):
    if RT.H[i] not in RT.PK: return i, None
    F, p, _ = RM.fields(i); L = FL.lines(*F, 0, pick=RT.PK[RT.H[i]]); return i, L[0] if L else None


if __name__ == '__main__':
    HP, SPT, D, VW, AP, OUT = sys.argv[1:7]; t0 = time.time(); RT.setup(HP, SPT, D); _, RT.LW.AX, RT.AQ = pickle.load(open(AP, 'rb')); E = json.load(open(f'{VW}/events.json'))['events']; J = {e['id']: np.flatnonzero((RT.H >= pd.Timestamp(e['start'])) & (RT.H <= pd.Timestamp(e['end']))) for e in E if e['id'] <= 268}; I = sorted({i for v in J.values() for i in v}); print('事例', len(J), '時刻', len(I), flush=True)
    with Pool(4) as pool: C = dict(pool.imap(cand, I, chunksize=16)); N = dict(pool.imap(now, I, chunksize=16))
    print(round(time.time() - t0), '秒', flush=True); P = {'今の線': {i: m for i, m in N.items() if m}}
    for mid in (0, 1):
        for k, w in SEL.items():
            o = {}
            for v in J.values():
                for a, b in FL.chain([[(w(m), m['xy']) for m in C[i][mid]] for i in v]): o[v[a]] = C[v[a]][mid][b]
            P[f"{'中' if mid else '0'}・{k}"] = o
    pickle.dump((J, P), open(OUT, 'wb'))
    I3 = set(I[::3]); G = [(i, k, m, N[i]['xy'] if N.get(i) else None) for k, o in P.items() for i, m in o.items() if i in I3]
    with Pool(4) as pool: Z = pool.map(rate, G, chunksize=32)
    X = pd.DataFrame([dict(z, i=i, k=k) for i, k, z in Z]); com = set.intersection(*(set(X.i[X.k == k]) for k in P)); O = X.groupby('k')[['気温差', '風の差', '角度', '曲がり', '長さ', '差のない組', '離れ']].mean(); O['共通_気温差'] = X[X.i.isin(com)].groupby('k').気温差.mean(); O['共通_風の差'] = X[X.i.isin(com)].groupby('k').風の差.mean(); O['共通_差なし'] = X[X.i.isin(com)].groupby('k').差のない組.mean()
    def six(o, v):
        r = b = g = 0
        for i in v:
            if i in o: r += 1 + (g if r else 0); g = 0
            else:
                g += 1
                if g > 1: r = 0
            b = max(b, r)
        return b >= 6
    O['時刻%'] = {k: 100 * len(set(o) & set(I)) / len(I) for k, o in P.items()}; O['6時間以上の事例'] = {k: sum(six(o, v) for v in J.values()) for k, o in P.items()}; O['1時間の動き'] = {k: np.median([FL.away(o[i]['xy'], o[i + 1]['xy']) for i in o if i + 1 in o]) for k, o in P.items()}; print('採点した時刻', X.groupby('k').size().to_dict(), '共通', len(com)); print(O.loc[list(P)].round(2).to_string()); print(round(time.time() - t0), '秒')
