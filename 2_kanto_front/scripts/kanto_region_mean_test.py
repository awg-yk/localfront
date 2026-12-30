"""試し(2026-12-30)の続き: F ≥ 1 の領域の「まわりの平均気温」の線の細かい比べ。kanto_region_line_test.py と同じ採点。採用していない。
線 = 気温が、まわり S km(ガウス)の F ≥ 1 の所の、F で重みを付けた平均気温と同じになる所。線の選び方は今と同じ(50 km以上、5 ℃以上の組と交わる、熊谷など。その中で F の合計が最大)で、今の線を見ない。
  平均S = 重み F / 等平均20 = F ≥ 1 の格子をどれも同じ重みで平均 / 領域の平均 = 領域ぜんぶの F 重み付き平均の気温の等温線1本(場所ごとに変えない)
使い方: python3 kanto_region_mean_test.py <hourly.pkl> <地点.csv> <data> <何時刻おきか> <監視局のキャッシュ.pkl> <出力.pkl>
        python3 kanto_region_mean_test.py <同じ3つ> events 0 <出力.pkl>   … 268事例の全時刻で候補を出し、続く時刻の離れ20 km以内でつないで、6時間以上続く事例を数える"""
import sys, pickle, time
import numpy as np, pandas as pd
from multiprocessing import Pool
import kanto_grid as K, kanto_front_line as FL, kanto_strong_lines as SL, kanto_region_line_test as RT, kanto_weighted_line_test as WL
S = (10, 15, 20, 25, 30, 50)


def cand(i, p, Z):
    o = []; C = RT.C
    for m in FL.trace(p, Z, 0, FL.L_MIN, '南東', True):
        s = SL.sides(C['xy'], RT.A, RT.B, m); v = (C['T'][i][RT.A] - C['T'][i][RT.B]) * s / np.minimum(RT.DS, 10) * 10; v = v[(s != 0) & np.isfinite(v)]
        if len(v) and v.max().round(3) >= SL.T_MIN: o.append((m['ff'] * m['len'], m['xy']))
    return sorted(o, key=lambda q: -q[0])


def fields(i): F = [K.interp(RT.C['xy'], RT.C[k][i], RT.C['mask']) for k in 'TVU']; p = FL.prepare(*F); return F, p, np.where(p['H'] >= FL.FMIN, p['H'], 0)


def one(i):
    if RT.H[i] not in RT.PK: return None
    F, p, W = fields(i); L = FL.lines(*F, 0, pick=RT.PK[RT.H[i]])
    if not L: return None
    m = L[0]; R = RT.region(p['H'], m['base']['xy']); Q = {'今': [(0, m['xy'])], '等温線だけ': [(0, m['base']['xy'])]}
    for s in S: Q[f'平均{s}'] = cand(i, p, WL.center(p['T'], W, (s,)))
    Q['等平均20'] = cand(i, p, WL.center(p['T'], (W > 0).astype(float), (20,)))
    if R: h, on, _ = R; c = np.average(np.nan_to_num(FL.RI(FL.AX, p['T'], bounds_error=False)((RT.Y2, RT.X2))[on]), weights=h[on]); Q['領域の平均'] = cand(i, p, p['T'] - c)
    else: Q['領域の平均'] = []
    return RT.H[i], {k: len(q) for k, q in Q.items()}, {k: RT.score(q[0][1], i, m, p) if q else None for k, q in Q.items()}, {k: q[0][1].astype(np.float32) if q else None for k, q in Q.items()}


def ev(i): _, p, W = fields(i); return cand(i, p, WL.center(p['T'], W, (20,)))


if __name__ == '__main__':
    RT.setup(*sys.argv[1:4]); H = RT.H; t0 = time.time()
    if sys.argv[4] == 'events':
        E = pd.read_csv(f'{sys.argv[3]}/speed_spans.csv', parse_dates=['start', 'end'])
        with Pool(4) as p: Q = dict(zip(H, p.map(ev, range(len(H)), chunksize=16)))
        pickle.dump(Q, open(sys.argv[6], 'wb')); o = []
        for e in E.itertuples(): h = pd.date_range(e.start, e.end, freq='h'); c = FL.chain([Q[t] for t in h]); o.append((e.event, len(h), c[-1][0] - c[0][0] + 1 if c else 0))
        o = pd.DataFrame(o, columns=['No', '時間', '続く']); print('事例', len(o), '時刻', o.時間.sum(), '6時間以上続く', (o.続く >= 6).sum(), '続く時間の割合', round(o.続く.sum() / o.時間.sum(), 3), '続かない', o[o.続く < 6].values.tolist(), '候補の数 0本・1本・2本以上', [round(np.mean([f(len(q)) for q in Q.values()]), 3) for f in (lambda n: n == 0, lambda n: n == 1, lambda n: n > 1)], round(time.time() - t0), '秒'); sys.exit()
    h_, RT.LW.AX, RT.AQ = pickle.load(open(sys.argv[5], 'rb')); st = int(sys.argv[4]); I = sorted({j for i in range(6, len(H) - 1, st) for j in (i, i + 1)})
    with Pool(2) as p: R = [r for r in p.imap(one, I, chunksize=6) if r]
    pickle.dump(R, open(sys.argv[6], 'wb')); ks = list(R[0][2]); X = {r[0]: r[3] for r in R}; h = pd.Timedelta('1h'); core = [k for k in ks if k not in ('平均10', '領域の平均')]; G = [r for r in R if all(r[2][k] for k in core)]; o = {}; print(len(R), '時刻、比べられる', len(G), round(time.time() - t0), '秒')
    for k in ks:
        d = pd.DataFrame([g[2][k] or {} for g in G], index=[g[0] for g in G]); a = np.array([FL.away(X[t - h][k], X[t][k]) for t in X if t - h in X and X[t][k] is not None and X[t - h][k] is not None]); o[k] = dict(線なし=100 * np.mean([r[2][k] is None for r in R]), 候補数=np.mean([r[1][k] for r in R]), **{n: d[n].mean() for n in ('気温差', '風の差', '角度', '横切り', '頂上', '頂上弱')}, **{n: d[n].median() for n in ('曲がり', '長さ', '離れ')}, 動き1h=np.median(a), 飛び20=100 * (a > 20).mean())
    print(pd.DataFrame(o).round(2).to_string()); g = np.random.default_rng(1); day = np.array([str(r[0].date()) for r in G]); u = np.unique(day); ix = [np.flatnonzero(day == x) for x in u]
    for n in ('気温差', '風の差', '角度', '頂上'):
        z = np.array([[r[2][k][n] for k in ('今', '平均20')] for r in G]); w = z[:, 1] - z[:, 0]; b = [np.nanmean(w[np.concatenate([ix[q] for q in g.integers(0, len(ix), len(ix))])]) for _ in range(1000)]; print(n, '平均20 − 今', round(np.nanmean(w), 2), '95%', np.percentile(b, [2.5, 97.5]).round(2))
