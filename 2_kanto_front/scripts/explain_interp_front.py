"""説明用: 補間の方法と前線(kanto_interp_front_test.py)。左 = 人工の前線の断面、右 = 今の線から10 km以内の地点を抜いて当てた誤差。
続けて、補間だけを「かどのある補間」に替えたときの線の位置の差(線の選び方は同じ。その時刻だけで合計が一番大きい等温線)と、誤差の差の95%の範囲(事例ごとに選び直す)を出す。
使い方: python3 explain_interp_front.py <hourly.pkl> <地点.csv> <viewer> <出力.png>"""
import sys; OUT = sys.argv[4]
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from multiprocessing import Pool
import kanto_interp_front_test as I, kanto_step_field_test as Q, kanto_grid as K, kanto_front_line as FL
from scipy.spatial import cKDTree
NM = {'薄板スプライン(今)': ('薄板スプライン(今)', '#8a2be2'), 'かどのある補間(距離に比例)': ('かどのある補間', '#0f8a5f'), '一番近い地点(矩形)': ('一番近い地点(矩形)', '#d9602f')}


def best(X, f):
    F = []
    for k in range(3):
        ok = np.isfinite(X[:, k]); z = np.full(K.GX.shape, np.nan); z[Q.mask] = f(Q.xy[ok], X[ok][:, [k]], np.c_[K.GX[Q.mask], K.GY[Q.mask]])[:, 0]; F.append(z)
    C = FL.candidates(FL.prepare(*F)); return max(C, key=lambda m: m['ff'] * m['len'])['xy'] if C else None


def two(a): X = np.array(I.A.sel(a[1])).T; return [best(X, I.M[k]) for k in list(NM)[:2]]
def err(a): return a[0], np.array(I.one(a))


if __name__ == '__main__':
    L = Q.lines_now(); I.A = Q.Data(pd.DatetimeIndex(sorted({t for _, t, _ in L}))); n = list(I.M)
    with Pool(4) as p: R = p.map(err, L[::2], chunksize=10); W = p.map(two, L[::6], chunksize=5)
    ev = np.concatenate([[e] * len(r) for e, r in R]); r = np.concatenate([r for _, r in R]); q = r[:, 0] <= 10; ev, r = ev[q], r[q]; a, b = n.index('薄板スプライン(今)'), n.index('かどのある補間(距離に比例)'); G = [r[ev == e] for e in np.unique(ev)]; g = np.random.default_rng(1)
    for k, nm in ((0, '気温'), (1, '風')): d = np.array([(x[:, 1 + 2 * b + k] - x[:, 1 + 2 * a + k]).sum() for x in G]); c = np.array([len(x) for x in G]); s = [d[i].sum() / c[i].sum() for i in (g.integers(0, len(G), len(G)) for _ in range(4000))]; print(nm, 'かど − 薄板', (d.sum() / c.sum()).round(3), np.percentile(s, [2.5, 97.5]).round(3))
    D = [np.median(cKDTree(FL.resample(y)).query(x)[0]) for x, y in W if x is not None and y is not None]; print('時刻', len(W), '線あり 薄板・かど', sum(x is not None for x, _ in W), sum(y is not None for _, y in W), '線の差 中央・75・90%', np.percentile(D, [50, 75, 90]).round(1), '10 km以内', np.mean(np.array(D) <= 10).round(2))
    plt.rcParams.update({'font.family': 'IPAPGothic', 'font.size': 13}); f, (u, v) = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=.62)); y0 = -30.; y = np.arange(-40, 40.1, .5); st = lambda z: 10 - 5 * np.tanh(z / (2.5 / np.arctanh(.8))); u.plot(y, st(y), color='#222', lw=2.6, label='本当の気温(人工の前線、幅5 km)')
    for k, (nm, c) in NM.items(): u.plot(y, I.M[k](Q.xy, st(Q.xy[:, 1] - y0)[:, None], np.c_[np.full(len(y), -5.), y + y0])[:, 0], color=c, lw=2.6, label=nm)
    u.set(xlabel='前線からの距離(km)  ← 南 … 北 →', ylabel='気温(℃)', ylim=(3, 20.5), xlim=(-40, 40)); u.legend(frameon=False, loc='upper right'); u.set_title('前線の断面(1つの例): どの方法も、間は分からない', loc='left', fontsize=15)
    E = r[:, 1:].mean(0).reshape(len(n), 2); o = [k for k in n if 'ならしなし' not in k]; o.sort(key=lambda k: -E[n.index(k)].sum())
    for i, k in enumerate(o): t, w = E[n.index(k)]; v.plot([t, w], [i, i], color='#ddd', lw=2, zorder=1); v.scatter(t, i, s=95, color='#c2410c', zorder=2); v.scatter(w, i, s=95, color='#1f5fa8', marker='s', zorder=2); v.annotate(f'{t:.2f}', (t, i), xytext=(0, 9), textcoords='offset points', ha='center', fontsize=11); v.annotate(f'{w:.2f}', (w, i), xytext=(0, 9), textcoords='offset points', ha='center', fontsize=11)
    v.set_yticks(range(len(o)), [NM[k][0] if k in NM else k for k in o]); v.set(xlim=(1.5, 3.2), ylim=(-.5, len(o) - .3), xlabel='誤差の平均(気温 ℃、風 m/s)。小さいほど良い'); v.scatter([], [], s=95, color='#c2410c', label='気温'); v.scatter([], [], s=95, color='#1f5fa8', marker='s', label='風'); v.legend(frameon=False, loc='lower right', bbox_to_anchor=(1, .55)); v.set_title('実際の事例: 前線から10 km以内の地点を当てる誤差', loc='left', fontsize=15, x=-.45); [a_.spines[['top', 'right']].set_visible(False) for a_ in (u, v)]; f.savefig(OUT, dpi=130, bbox_inches='tight')
