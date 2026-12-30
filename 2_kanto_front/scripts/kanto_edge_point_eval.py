"""kanto_edge_point_test.py の結果(測定局との比べ、線のつながり)をまとめる。使い方: python3 kanto_edge_point_eval.py <出力.pkl>"""
import sys, pickle, numpy as np, pandas as pd
W, ME = pickle.load(open(sys.argv[1], 'rb')); R = [r for w in W for r in w[0]]; C = pd.DataFrame([r for w in W for r in w[1]], columns='ev t n best k1 k2 k3'.split()); M = ME + ['今の線']; g = np.random.default_rng(0)
rows = []; one = []
for ev, t, e, L, dT, st, bx, s, th, now, *x in R:
    x = np.r_[x, now]; w = th > .5; mis = (s[None] > x[:, None]) != w[None]; rows.append((ev, len(s), st, bx, L, dT, now == now, *(mis.sum(1) / 1)))
    if len(s) >= 2:
        q = np.sort(s); cut = np.r_[0, (q[1:] + q[:-1]) / 2, 1]; c = [((s > z) != w).sum() for z in cut]; b = int(np.argmin(c)); lo, hi = np.r_[0, q][b], np.r_[q, 1][b]; one.append((ev, len(s), st, L, min(c), c.count(min(c)) == 1, (lo + hi) / 2, (hi - lo) * L, *x))
D = pd.DataFrame(rows, columns=['ev', 'n', 'st', 'bx', 'L', 'dT', 'on', *M]); O = pd.DataFrame(one, columns=['ev', 'n', 'st', 'L', 'mis', 'uni', 'x', 'gap', *M])
def boot(d, a, b): S = d.groupby('ev')[['n', a, b]].sum().values; r = [(lambda z: (z[1] - z[2]) / z[0])(S[g.integers(len(S), size=len(S))].sum(0)) * 100 for _ in range(2000)]; return np.percentile(r, [2.5, 97.5]).round(1)
print('事例', D.ev.nunique(), '辺×時刻', len(D), '測定局の値', D.n.sum(), '案B が交わる', D.bx.mean().round(3)); print('案A: 両側とも相手へ向かう', (D.st == 3).mean().round(2), '寒気側だけ', (D.st == 1).mean().round(2), '暖気側だけ', (D.st == 2).mean().round(2), 'どちらも向かわない', (D.st == 0).mean().round(2))
for nm, d, m in (('5 ℃以上の辺すべて', D, ME), ('今の線が横切る辺', D[D.on], M), ('両側の風がぶつかる辺', D[D.st == 3], ME)): print('---', nm, len(d), '測定局を反対側に入れる割合 % (真ん中との差の95%)'); print(' / '.join(f'{k} {d[k].sum() / d.n.sum() * 100:.1f} {"" if k == "真ん中" else boot(d, k, "真ん中")}' for k in m))
print('--- 測定局の位置(2局以上、入れ違い0、すき間が辺の半分以下)との差 km: 中央値 / 平均 / 90%、相関'); Z = O[(O.mis == 0) & O.uni & (O.gap <= O.L / 2)]; print('辺', len(Z), '事例', Z.ev.nunique(), 'すき間の中央値', Z.gap.median().round(1), '位置 x の中央値', Z.x.median().round(2), '10〜90%', Z.x.quantile([.1, .9]).round(2).tolist())
for nm, d, m in (('すべて', Z, ME), ('今の線が横切る', Z[Z['今の線'].notna()], M), ('風がぶつかる', Z[Z.st == 3], ME)):
    print(nm, len(d))
    for k in m: e = (d[k] - d.x).abs() * d.L; print(f'   {k}: {e.median():.1f} / {e.mean():.1f} / {e.quantile(.9):.1f}  相関 {d[k].corr(d.x):.2f}')
d = Z[Z.st == 3]; b = np.polyfit(d['案A'], d.x, 1); ev = d.ev.unique(); G = {e: q for e, q in d.groupby('ev')}; sl = [np.polyfit(*(lambda q: (q['案A'], q.x))(pd.concat([G[e] for e in g.choice(ev, len(ev))])), 1)[0] for _ in range(500)]; print('案A の比 → 測定局の位置 の傾き(1 なら案A のとおり、0 なら無関係)', b.round(2), '95%', np.percentile(sl, [2.5, 97.5]).round(2)); print(d.groupby(pd.cut(d['案A'], [-.01, .2, .4, .6, .8, 1.01])).x.agg(['median', 'mean', 'size']).round(2).to_string())
print('--- つながり: 時刻', len(C), '5 ℃以上の辺がない', (C.n == 0).mean().round(2), '線の数の中央値(ある時刻)', C.n[C.n > 0].median(), '2本以上', (C.n > 1).mean().round(2), '一番長い線 中央値 km', C.best.median().round(0), '50 km以上', (C.best >= 50).mean().round(2)); s = C[['k1', 'k2', 'k3']].sum(); print('5 ℃以上の辺を持つ三角形のうち、1本だけ(行き止まり)・2本・3本(枝分かれ)', (s / s.sum()).round(2).tolist())
print('--- 組み合わせ: 事例を5つに分け、残りで決めた式を当てる(風がぶつかる辺、差の中央値 / 平均 / 90% km)'); d = Z[Z.st == 3].copy(); u = d.ev.unique(); f = dict(zip(u, g.permutation(len(u)) % 5)); d['f'] = d.ev.map(f)
P = {'真ん中(定数)': [], '定数(学習)': [], '案A を弱める': ['案A'], '補間の気温(式で調整)': ['補間の気温'], '補間の気温 + 案A': ['補間の気温', '案A'], '補間の気温 + 案A + 案B + 案C + 補間のF': ['補間の気温', '案A', '案B', '案C', '補間のF']}
for k, c in P.items():
    p = np.full(len(d), .5)
    if k != '真ん中(定数)':
        for i in range(5): a, b = d[d.f != i], d[d.f == i]; X = lambda q: np.c_[np.ones(len(q)), q[c].values] if c else np.ones((len(q), 1)); p[d.f.values == i] = X(b) @ np.linalg.lstsq(X(a), a.x.values, rcond=None)[0]
    e = np.abs(p - d.x) * d.L; print(f'   {k}: {e.median():.2f} / {e.mean():.2f} / {e.quantile(.9):.1f}')
if len(sys.argv) > 2: d[['案A', 'x', 'ev']].to_csv(sys.argv[2], index=False)
