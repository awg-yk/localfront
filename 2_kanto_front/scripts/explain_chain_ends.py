"""ユーザーの案(2027-01-01)の図: 5 ℃以上の組(暖かい側だけに海からの風)を、同じ地点でつながる線にして、端から端の距離を測る。左 = 今の条件、右 = 案。
使い方: python3 explain_chain_ends.py <kanto_pair_chain_test.py の出力.pkl> <kanto_chain_once_test.py の出力.pkl> <viewer> <出力.png> <事例の番号>=<時刻>…"""
import sys, pickle, json
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, kanto_grid as K
from matplotlib import font_manager as fm
plt.rcParams['font.family'] = [f.name for f in fm.fontManager.ttflist if 'CJK JP' in f.name or 'IPA' in f.name or 'Gothic' in f.name][:1] or 'sans-serif'
d = pickle.load(open(sys.argv[1], 'rb')); o = pickle.load(open(sys.argv[2], 'rb')); I, xy, A, B, ok, T = (d[k] for k in ('I', 'xy', 'A', 'B', 'ok', 'T')); M = (xy[A] + xy[B]) / 2; Q = [q.split('=') for q in sys.argv[5:]]; RED = '#c8102e'
fig, ax = plt.subplots(2, len(Q), figsize=(5.6 * len(Q), 14.6), squeeze=False); far = lambda P: (lambda D: (D.max(), P[list(np.unravel_index(D.argmax(), D.shape))]))(np.hypot(*(P[:, None] - P[None]).transpose(2, 0, 1)))
for c, (no, t) in enumerate(Q):
    t = pd.Timestamp(t); i = I.get_loc(t); fr = [f for f in json.load(open(f'{sys.argv[3]}/ev_{no}.json'))['frames'] if pd.Timestamp(f['t']) == t][0]; u = np.flatnonzero(ok[i]); g = o['G']['風つき', '端', i]
    for r, (nm, use, P) in enumerate((('今の条件', u, M[u]), ('つながった線の端から端', g, xy[np.unique(np.r_[A[g], B[g]])]))):
        a = ax[r, c]; seg = lambda k, **q: a.plot(xy[[A[k], B[k]], 0], xy[[A[k], B[k]], 1], **q); [seg(k, color='#dddddd', lw=.7, zorder=1) for k in range(len(A))]; [seg(k, color=RED if k in use else '#9a9a9a', lw=3.2, zorder=3) for k in u]
        s, z = far(P); a.plot(z[:, 0], z[:, 1], '--o', color='#1f4fa0', lw=1.8, ms=6, zorder=5)
        for l in fr['lines']: q = (np.array(l['p']) - [140, 36]) * [K.KX, K.KY]; a.plot(q[:, 0], q[:, 1], 'k', lw=2.6, zorder=4)
        a.scatter(xy[:, 0], xy[:, 1], c=T[i], cmap='RdYlBu_r', s=50, edgecolor='#333', lw=.6, zorder=6); [a.annotate(f'{v:.0f}', p, xytext=(5, 4), textcoords='offset points', fontsize=9, zorder=7) for v, p in zip(T[i], xy) if v == v]
        a.set_aspect('equal'); a.axis('off'); a.set_title(f'{nm}: {s:.0f} km\nNo.{no}  {t:%Y-%m-%d} {t.hour}時', fontsize=14)
fig.text(.5, .008, '赤 = 測るのに使った5 ℃以上の組   灰色の太線 = 使わなかった5 ℃以上の組\n青の点線 = 測った距離   黒 = 不連続線   数字 = 気温(℃)', ha='center', fontsize=13); plt.tight_layout(rect=(0, .04, 1, 1)); plt.savefig(sys.argv[4], dpi=90)
