"""説明用(2026-12-30): 風の線を 0・0.5・1 m/s に変えたときの、温度傾度の極大を通る等温線との中間の線(kanto_wind_level_line_test.py の出力)。細い線 = 風の成分の等値線、太い線 = 中間の線
使い方: python3 explain_wind_level.py <hourly.pkl> <地点.csv> <data> <level.pkl> <出力.png> <時刻> …(6つ)"""
import sys, pickle, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import kanto_grid as K, kanto_region_line_test as RT, kanto_region_mean_test as RM
RT.setup(*sys.argv[1:4]); J, P = pickle.load(open(sys.argv[4], 'rb')); T = pd.DatetimeIndex(sys.argv[6:]); plt.rcParams.update({'font.family': 'IPAPGothic', 'font.size': 14}); fig, ax = plt.subplots(2, 3, figsize=(23, 22), constrained_layout=True); NO = {i: n for n, v in J.items() for i in v}; CO = {0: '#0b4fb3', .5: '#0a8f4f', 1: '#d0117a'}
for a, t in zip(ax.ravel(), T):
    i = RT.H.get_loc(t); F, p, W = RM.fields(i); n = P['今の線'].get(i); M = {lv: P[f'{lv} m/s'].get(i) for lv in CO}; ty = next((m['ty'] for m in M.values() if m), '南'); w = p['fv'].W if ty == '南' else p['fu'].W; gy, gx = np.gradient(p['T'], K.DY, K.DX); h = a.contourf(K.GX, K.GY, np.hypot(gx, gy) * 10, np.arange(0, 3.3, .25), cmap='YlOrBr', alpha=.55, extend='max')
    for lv, c in CO.items(): a.contour(K.GX, K.GY, w, [lv], colors=c, linewidths=1.7, linestyles='-')
    for lv, c in CO.items():
        m = M[lv]
        if m: a.plot(*m['xy'].T, color='w', lw=7, zorder=4); a.plot(*m['xy'].T, color=c, lw=4.6, zorder=5)
        a.plot([], [], color=c, lw=4.6, label=f"{lv} m/s との中間(" + (f"{m['c']:.1f} ℃" if m else '線なし') + (')' if not m or m['ty'] == ty else '、別の成分)'))
    if n: a.plot(*n['xy'].T, 'k--', lw=3.4, zorder=6, label='今の線')
    xy = RT.C['xy']; a.barbs(*xy.T, RT.C['U'][i] * 2, RT.C['V'][i] * 2, length=5.5, linewidth=.9, zorder=6)
    for (x, y), z in zip(xy, RT.C['T'][i]):
        if np.isfinite(z) and -108 < y < 60 and -78 < x < 78: a.text(x + 1.5, y + 2, f'{z:.1f}', fontsize=10.5, zorder=7, bbox=dict(boxstyle='round,pad=.08', fc='w', ec='none', alpha=.8))
    a.set(xlim=(-82, 82), ylim=(-112, 118), aspect='equal', xticks=[], yticks=[]); a.set_title(f"No.{NO[i]}  {t:%Y-%m-%d %-H時}  ({'南北' if ty == '南' else '東西'}成分)", fontsize=19); a.legend(loc='upper left', fontsize=13.5, framealpha=1).set_zorder(20)
fig.colorbar(h, ax=ax, shrink=.5, pad=.01).set_label('温度傾度(℃/10 km、10 kmの幅でならした気温)', fontsize=15); fig.savefig(sys.argv[5], dpi=58, facecolor='white')
