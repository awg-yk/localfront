"""隣どうしの組を、気温差の大きいほうへたどる線の図(2026-12-30、ユーザーの案の試し。採用していない)。上 = 今の線、下 = たどる線。No.1(2009-11-04)の3時刻(今の線がある時刻から)。線がまたぐ組: 赤 = 5 ℃以上、橙 = 1〜5 ℃、青 = 1 ℃未満か逆。
使い方: python3 explain_follow_pairs.py <hourly.pkl> <地点.csv> <data> <出力.png> <下の段の方法(たどる・端を延ばす・たどる 傾度・端 傾度)> [上の段の方法。なければ今の線]"""
import sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.family': 'IPAGothic', 'font.size': 14})
import kanto_grid as K, kanto_front_line as FL, kanto_region_line_test as RT, kanto_edge_cut_line_test as EC, kanto_follow_pairs_line_test as FP, kanto_gradient_line_test as GL
H = pd.date_range('2009-11-04 18:00', '2009-11-05 00:00', freq='h'); G = GL.setup(sys.argv[1], sys.argv[2], H); N = G['N']; xy = G['xy']; RT.C = dict(xy=xy, mask=G['mask'], **{k: G[k].astype(float) for k in 'TVU'}); RT.A, RT.B, RT.DS, RT.H, RT.PK = G['A'], G['B'], G['DS'], H, FL.picks(sys.argv[3]); FP.setup(); M = sys.argv[5]; UP = sys.argv[6] if len(sys.argv) > 6 else '今'; NAME = {'今': '今の線', '端を延ばす': '案(両端を気温差の大きいほうへ延ばす)', 'たどる': '気温差の大きいほうへたどる', 'たどる 傾度': '温度傾度の大きいほうへたどる', '端 傾度': '案(両端を温度傾度の大きいほうへ延ばす)'}; TS = ['2009-11-04 18:00', '2009-11-04 19:00'] + (['2009-11-04 21:00'] if UP == '今' else [])
fig, ax = plt.subplots(2, len(TS), figsize=(6.67 * len(TS), 14.4))
for c, t in enumerate(map(pd.Timestamp, TS)):
    i = H.get_loc(t); m, p, on, Q = FP.lines(i); T = RT.C['T'][i]; print(t, {k: None if q is None else (q[0].round().tolist(), q[-1].round().tolist(), round(FL.length(q))) for k, q in Q.items()})
    for r, k in enumerate((UP, M)):
        a = ax[r, c]; q = Q[k]; a.pcolormesh(K.GX, K.GY, np.ma.masked_less(np.ma.masked_invalid(p['H']), FL.FMIN), cmap='Purples', vmin=-4, vmax=22); a.set(xlim=(-62, 62), ylim=(-100, 10), aspect='equal', xticks=[], yticks=[]); a.set_title(f"{NAME[k]}  {t:%-H時}{'' if q is not None else '  線なし'}", fontsize=16)
        if q is not None:
            v, _, s = EC.crossed(i, q, m); print('  ', k, [(N[x], N[y], round(float(z), 1)) for x, y, z in zip(RT.A[s], RT.B[s], v)])
            for x, y, z in zip(RT.A[s], RT.B[s], v): a.plot(*xy[[x, y]].T, color='#d0021b' if z >= 5 else '#e08a00' if z >= 1 else '#1f6fd0', lw=3.5, zorder=4)
            a.plot(*q.T, color='w', lw=7, zorder=5); a.plot(*q.T, color='k', lw=4.5, zorder=6)
        for n, (x, y), z in zip(N, xy, T):
            if np.isfinite(z): a.text(x, y, f'{n}\n{z:.1f}' if n in ('千葉', '佐倉', '茂原', '牛久', '木更津', '我孫子', '越谷', '船橋') else f'{z:.1f}', ha='center', va='center', fontsize=11.5, clip_on=True, zorder=7, bbox=dict(boxstyle='round,pad=.12', fc='w', ec='#888', lw=.6, alpha=.9))
fig.suptitle('No.1(2009年11月4日) 線がまたぐ2地点の気温差  赤 = 5 ℃以上、橙 = 1〜5 ℃、青 = 1 ℃未満(または逆)。黒 = 線、紫 = 前線形成関数が1以上', fontsize=19 if UP == '今' else 13); fig.tight_layout(rect=(0, 0, 1, .98)); fig.savefig(sys.argv[4], dpi=72, facecolor='white')
