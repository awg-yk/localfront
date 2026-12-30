"""説明用(2026-12-30): 温度傾度の極大を通る等温線と、風の 0 m/s の線の中間(kanto_peak_isotherm_zero_test.py)。★ = 傾度の極大。背景 = 温度傾度(℃/10 km、10 km でならした気温)
使い方: python3 explain_peak_isotherm.py <hourly.pkl> <地点.csv> <data> <peak.pkl> <出力.png> <時刻> …(6つ)"""
import sys, pickle, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import kanto_grid as K, kanto_front_line as FL, kanto_region_line_test as RT, kanto_region_mean_test as RM
RT.setup(*sys.argv[1:4]); J, P = pickle.load(open(sys.argv[4], 'rb')); T = pd.DatetimeIndex(sys.argv[6:]); plt.rcParams.update({'font.family': 'IPAPGothic', 'font.size': 14}); fig, ax = plt.subplots(2, 3, figsize=(23, 22), constrained_layout=True); NO = {i: n for n, v in J.items() for i in v}
for a, t in zip(ax.ravel(), T):
    i = RT.H.get_loc(t); F, p, W = RM.fields(i); m = P['極大の等温線と0'].get(i); n = P['今の線'].get(i); w = p['fv'].W if m['ty'] == '南' else p['fu'].W; gy, gx = np.gradient(p['T'], K.DY, K.DX); h = a.contourf(K.GX, K.GY, np.hypot(gx, gy) * 10, np.arange(0, 3.3, .25), cmap='YlOrRd', alpha=.75, extend='max'); a.contour(K.GX, K.GY, w, [0], colors='#0b4fb3', linewidths=3.4)
    for q, c, s, l in [(m['base']['xy'], '#a34700', '-', f"温度傾度の極大を通る等温線({m['c']:.1f} ℃)"), (m['xy'], '#0a8f4f', '-', '2本の中間の線')] + ([(n['xy'], 'k', '--', '今の線')] if n else []): a.plot(*q.T, color='w', lw=6.5, zorder=4); a.plot(*q.T, color=c, ls=s, lw=4, zorder=5, label=l)
    a.plot(*m['at'], '*', ms=26, mfc='#ffe600', mec='k', mew=1.4, zorder=8, ls='', label='温度傾度の極大')
    a.plot([], [], color='#0b4fb3', lw=3.4, label=f"{'南北' if m['ty'] == '南' else '東西'}成分の0 m/sの線"); xy = RT.C['xy']; a.barbs(*xy.T, RT.C['U'][i] * 2, RT.C['V'][i] * 2, length=5.5, linewidth=.9, zorder=6)
    for (x, y), z in zip(xy, RT.C['T'][i]):
        if np.isfinite(z) and -108 < y < 58 and -78 < x < 78: a.text(x + 1.5, y + 2, f'{z:.1f}', fontsize=10.5, zorder=7, bbox=dict(boxstyle='round,pad=.08', fc='w', ec='none', alpha=.8))
    a.set(xlim=(-82, 82), ylim=(-112, 118), aspect='equal', xticks=[], yticks=[]); a.set_title(f'No.{NO[i]}  {t:%Y-%m-%d %-H時}', fontsize=19); a.legend(loc='upper left', fontsize=13, framealpha=1).set_zorder(20)
fig.colorbar(h, ax=ax, shrink=.5, pad=.01).set_label('温度傾度(℃/10 km、10 kmの幅でならした気温)', fontsize=15); fig.savefig(sys.argv[5], dpi=58, facecolor='white')
