"""説明用(2026-12-30): F を使わず、等温線(温度傾度の合計が最大)と風の境の真ん中で引いた線(kanto_two_line_test.py の出力)と、今の線。上 = 0 m/s の線、下 = 両側の風の中間の線
使い方: python3 explain_two_line.py <hourly.pkl> <地点.csv> <data> <two.pkl> <出力.png> <時刻> …"""
import sys, pickle, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import kanto_grid as K, kanto_front_line as FL, kanto_region_line_test as RT, kanto_region_mean_test as RM, kanto_zero_wind_mean_line_test as ZW
RT.setup(*sys.argv[1:4]); J, P = pickle.load(open(sys.argv[4], 'rb')); T = pd.DatetimeIndex(sys.argv[6:]); plt.rcParams.update({'font.family': 'IPAPGothic', 'font.size': 14}); fig, ax = plt.subplots(2, len(T), figsize=(7.6 * len(T), 17), constrained_layout=True)
for r, (k, nm) in enumerate((('0・傾度', '0 m/sの線'), ('中・傾度', '両側の風の中間の線'))):
    for a, t in zip(ax[r], T):
        i = RT.H.get_loc(t); F, p, W = RM.fields(i); m = P[k].get(i); n = P['今の線'].get(i); ty = m['ty'] if m else '南'; w = p['fv'].W if ty == '南' else p['fu'].W; a.contourf(K.GX, K.GY, w, np.arange(-6, 7), cmap='RdBu_r', alpha=.5, extend='both')
        if r == 0: a.contour(K.GX, K.GY, w, [0], colors='#0b4fb3', linewidths=3)
        L = []
        if m: b = m['base']; L = [(b['xy'], '#a34700', '-', f"等温線({m['c']:.1f} ℃)"), (m['xy'], '#0a8f4f', '-', '2本の真ん中')]
        if m and r: L.insert(1, (FL.resample(b['xy'] + m['d'][:, None] * FL.normal(b['xy'], b['xy'], b['wn'])), '#0b4fb3', '-', nm))
        for q, c, s, l in L + ([(n['xy'], 'k', '--', '今の線')] if n else []): a.plot(*q.T, color='w', lw=6, zorder=4); a.plot(*q.T, color=c, ls=s, lw=3.8, zorder=5, label=l)
        if r == 0: a.plot([], [], color='#0b4fb3', lw=3, label=f"{'南北' if ty == '南' else '東西'}成分の0 m/sの線")
        xy = RT.C['xy']; a.barbs(*xy.T, RT.C['U'][i] * 2, RT.C['V'][i] * 2, length=5.5, linewidth=.9, zorder=6)
        for (x, y), z in zip(xy, RT.C['T'][i]):
            if np.isfinite(z) and -108 < y < 58 and -78 < x < 78: a.text(x + 1.5, y + 2, f'{z:.1f}', fontsize=10, zorder=7, bbox=dict(boxstyle='round,pad=.08', fc='w', ec='none', alpha=.8))
        a.set(xlim=(-82, 82), ylim=(-112, 62), aspect='equal', xticks=[], yticks=[]); a.set_title(f'{t:%Y-%m-%d %-H時}' + ('' if m else '(線なし)'), fontsize=18); a.legend(loc='upper left', fontsize=12.5, framealpha=1).set_zorder(20)
    ax[r, 0].set_ylabel(('上: ' if r == 0 else '下: ') + f'等温線と、{nm}', fontsize=17)
fig.savefig(sys.argv[5], dpi=58, facecolor='white')
