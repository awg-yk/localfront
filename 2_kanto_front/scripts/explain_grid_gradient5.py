"""説明用(2026-12-30): 格子の温度傾度(薄板スプライン、ならす前)で 5 ℃/10 km 以上・2.2 ℃/10 km 以上の格子と、5 ℃以上の隣どうしの組。
2.2 = 幅10 km で 5 ℃ 変わる人工の前線を、同じ地点で測って格子にしたときの値(kanto_grid_gradient5_test.py)
使い方: python3 explain_grid_gradient5.py <hourly.pkl> <地点.csv> <data> <出力.png> <時刻> …"""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import kanto_grid as K, kanto_front_line as FL, kanto_gradient_line_test as GL, kanto_grid_gradient5_test as Q
H = pd.DatetimeIndex(sys.argv[5:]); G = Q.G = GL.setup(sys.argv[1], sys.argv[2], H); PK = FL.picks(sys.argv[3]); plt.rcParams.update({'font.family': 'IPAPGothic', 'font.size': 14}); fig, ax = plt.subplots(1, len(H), figsize=(8.2 * len(H), 10.6), constrained_layout=True); xy, A, B = G['xy'], G['A'], G['B']
for i, (a, t) in enumerate(zip(ax, H)):
    T = G['T'][i].astype(float); F = [K.interp(xy, G[k][i].astype(float), G['mask']) for k in 'TVU']; g = Q.grad(F[0]); a.contourf(K.GX, K.GY, G['mask'].astype(float), [.5, 2], colors=['#f1f1ee'])
    for lo, c in ((2.2, '#fbc98a'), (5, '#c2410c')): a.pcolormesh(K.GX, K.GY, np.ma.masked_where(~(g >= lo), g * 0 + 1), cmap=matplotlib.colors.ListedColormap([c]), shading='nearest')
    d = abs(T[A] - T[B]) / np.minimum(G['DS'], 10) * 10
    for k in np.flatnonzero(d >= 5): a.plot(*xy[[A[k], B[k]]].T, color='#1f5fbf', lw=3, zorder=4)
    L = FL.lines(*F, 0, pick=PK[t]) if t in PK else []
    if L: a.plot(*L[0]['xy'].T, color='w', lw=7, zorder=5); a.plot(*L[0]['xy'].T, color='k', lw=4.5, zorder=6)
    for (x, y), v in zip(xy, T):
        if np.isfinite(v): a.text(x, y, f'{v:.1f}', ha='center', va='center', fontsize=11.5, zorder=7, bbox=dict(boxstyle='round,pad=.1', fc='w', ec='#999', lw=.5, alpha=.9))
    a.set(xlim=(-92, 82), ylim=(-122, 98), aspect='equal', xticks=[], yticks=[]); [s.set_visible(False) for s in a.spines.values()]; a.set_title(f'{t:%Y-%m-%d %-H時}  格子の最大 {np.nanmax(g):.1f} ℃/10 km', fontsize=17); print(t, np.nanmax(g).round(2), int((g >= 5).sum()), int((g >= 2.2).sum()), int((d >= 5).sum()))
fig.suptitle('赤 = 格子で5 ℃/10 km以上、橙 = 2.2以上、青 = 気温差5 ℃以上の隣どうしの組、黒 = 今の線', fontsize=18); fig.savefig(sys.argv[4], dpi=62, facecolor='white')
