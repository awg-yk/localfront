"""②の広がりの測り方の比べ(2027-01-01、ユーザーの指摘「前線と関係ないところで結んでしまう」): 今の②(つながりを問わない)/ 風の境目(暖かい側だけに海からの風がある隣どうしの組)を三角形でつないだ長さ / 不連続線をはさむ5 ℃以上の組だけ。
使い方: python3 explain_pair_chain.py <kanto_pair_chain_test.py の出力.pkl> <viewer> <出力.png> <事例の番号>=<時刻>…"""
import sys, pickle, json
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, kanto_grid as K, kanto_strong_lines as SL
from matplotlib import font_manager as fm
plt.rcParams['font.family'] = [f.name for f in fm.fontManager.ttflist if 'CJK JP' in f.name or 'IPA' in f.name or 'Gothic' in f.name][:1] or 'sans-serif'
d = pickle.load(open(sys.argv[1], 'rb')); I, xy, A, B, ok, G, T = (d[k] for k in ('I', 'xy', 'A', 'B', 'ok', 'G', 'T')); M = (xy[A] + xy[B]) / 2; Q = [q.split('=') for q in sys.argv[4:]]
fig, ax = plt.subplots(len(Q), 3, figsize=(16, 7.1 * len(Q)), squeeze=False); RED, YEL = '#c8102e', '#f0a500'
for r, (no, t) in enumerate(Q):
    t = pd.Timestamp(t); i = I.get_loc(t); fr = [f for f in json.load(open(f'{sys.argv[2]}/ev_{no}.json'))['frames'] if pd.Timestamp(f['t']) == t][0]; L = [(np.array(l['p']) - [140, 36]) * [K.KX, K.KY] for l in fr['lines']]; u = np.flatnonzero(ok[i]); x = np.zeros(len(A), bool)
    for w in L: x |= SL.sides(xy, A, B, dict(xy=w, wn=np.c_[-np.diff(w[:, 1]), np.diff(w[:, 0])])) != 0
    for c, (nm, use) in enumerate((('今の条件: 5 ℃以上の組を全部使う', u), ('案A: 風の境目がつながった所', G[i, '境1'][0] if (i, '境1') in G else u[:0]), ('案B: 不連続線をはさむ組だけ', u[x[u]]))):
        a = ax[r, c]; seg = lambda k, **q: a.plot(xy[[A[k], B[k]], 0], xy[[A[k], B[k]], 1], **q)
        for k in range(len(A)): seg(k, color='#dddddd', lw=.7, zorder=1)
        for k in np.setdiff1d(use, u): seg(k, color=YEL, lw=2.4, zorder=2)
        for k in u: seg(k, color=RED if k in use else '#9a9a9a', lw=3.2, zorder=3)
        s = 0
        if len(use): D = np.hypot(*(M[use][:, None] - M[use][None]).transpose(2, 0, 1)); s = D.max(); z = M[use][list(np.unravel_index(D.argmax(), D.shape))]; a.plot(z[:, 0], z[:, 1], '--o', color=RED, lw=1.6, ms=5, zorder=5)
        for w in L: a.plot(w[:, 0], w[:, 1], 'k', lw=2.6, zorder=4)
        a.scatter(xy[:, 0], xy[:, 1], c=T[i], cmap='RdYlBu_r', s=50, edgecolor='#333', lw=.6, zorder=6); [a.annotate(f'{v:.0f}', p, xytext=(5, 4), textcoords='offset points', fontsize=9, zorder=7) for v, p in zip(T[i], xy) if v == v]
        a.set_aspect('equal'); a.axis('off'); a.set_title(f'{nm}\nNo.{no}  {t:%Y-%m-%d} {t.hour}時  広がり {s:.0f} km', fontsize=14)
fig.text(.5, .008, '赤 = 測るのに使った5 ℃以上の組   灰色の太線 = 使わなかった5 ℃以上の組   黄 = つながった風の境目(5 ℃未満)\n赤の点線 = 測った距離   黒 = 不連続線   数字 = 気温(℃)', ha='center', fontsize=13)
plt.tight_layout(rect=(0, .04, 1, 1)); plt.savefig(sys.argv[3], dpi=100)
