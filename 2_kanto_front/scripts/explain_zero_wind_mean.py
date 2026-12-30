"""説明用(2026-12-30): 等温線・風の 0 m/s の線・その真ん中(kanto_zero_wind_mean_line_test.py の出力)と、今の線。
使い方: python3 explain_zero_wind_mean.py <hourly.pkl> <地点.csv> <data> <出力.png> <時刻> …"""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import kanto_grid as K, kanto_front_line as FL, kanto_region_line_test as RT, kanto_region_mean_test as RM, kanto_zero_wind_mean_line_test as Q
RT.setup(*sys.argv[1:4]); T = pd.DatetimeIndex(sys.argv[5:]); plt.rcParams.update({'font.family': 'IPAPGothic', 'font.size': 14}); fig, ax = plt.subplots(1, len(T), figsize=(8.4 * len(T), 9.6), constrained_layout=True)
for a, t in zip(ax, T):
    i = RT.H.get_loc(t); F, p, W = RM.fields(i); m = FL.lines(*F, 0, pick=RT.PK[t])[0]; b = m['base']; ty = '南' if abs(b['wn'][:, 1]).mean() >= abs(b['wn'][:, 0]).mean() else '東'; d, n = Q.zero(b['xy'], b['wn'], p, ty); w = p['fv'].W if ty == '南' else p['fu'].W; a.contourf(K.GX, K.GY, w, np.arange(-6, 7), cmap='RdBu_r', alpha=.55, extend='both'); a.contour(K.GX, K.GY, w, [0], colors='#0b4fb3', linewidths=3)
    for q, c, s, l in ((b['xy'], '#a34700', '-', f"等温線({m['c']:.1f} ℃)"), (Q.move(b['xy'], n, d / 2), '#0a8f4f', '-', '真ん中(波を足した線)'), (m['xy'], 'k', '--', '今の線')): a.plot(*q.T, color='w', lw=6.5, zorder=4); a.plot(*q.T, color=c, ls=s, lw=4, zorder=5, label=l)
    a.plot([], [], color='#0b4fb3', lw=3, label=f"{'南北' if ty == '南' else '東西'}成分の0 m/sの線"); u, v = RT.C['U'][i], RT.C['V'][i]; xy = RT.C['xy']; a.barbs(*xy.T, u * 2, v * 2, length=6, linewidth=1, zorder=6, clip_on=True)
    for (x, y), z in zip(xy, RT.C['T'][i]):
        if np.isfinite(z) and -108 < y < 58 and -78 < x < 78: a.text(x + 1.5, y + 2, f'{z:.1f}', fontsize=11, zorder=7, bbox=dict(boxstyle='round,pad=.08', fc='w', ec='none', alpha=.8))
    a.set(xlim=(-82, 82), ylim=(-112, 62), aspect='equal', xticks=[], yticks=[]); a.set_title(f'{t:%Y-%m-%d %-H時}', fontsize=19); a.legend(loc='upper left', fontsize=13, framealpha=1).set_zorder(20)
fig.suptitle('色 = 風の成分(赤 = 南風・東風、青 = 北風・西風)、数字 = 気温(℃)', fontsize=18); fig.savefig(sys.argv[4], dpi=62, facecolor='white')
