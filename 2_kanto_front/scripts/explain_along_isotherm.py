"""説明用(2026-12-30): 今の線(等温線と風 1 m/s の線の中間)と、その線の平均気温の等温線(kanto_along_isotherm_test.py の「中間の気温」)。細い茶 = 1 ℃ごとの等温線、青 = 風の成分 1 m/s の線
使い方: python3 explain_along_isotherm.py <hourly.pkl> <地点.csv> <data> <along.pkl> <出力.png> <時刻> …(6つ)"""
import sys, pickle, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator as RI
import kanto_grid as K, kanto_front_line as FL, kanto_region_line_test as RT, kanto_region_mean_test as RM
RT.setup(*sys.argv[1:4]); J, P = pickle.load(open(sys.argv[4], 'rb')); T = pd.DatetimeIndex(sys.argv[6:]); plt.rcParams.update({'font.family': 'IPAPGothic', 'font.size': 14}); fig, ax = plt.subplots(2, 3, figsize=(23, 21), constrained_layout=True); NO = {i: n for n, v in J.items() for i in v}
for a, t in zip(ax.ravel(), T):
    i = RT.H.get_loc(t); F, p, W = RM.fields(i); m = P['今の線'][i]; e = P['中間の気温'][i]; w = p['fv' if m['ty'] == '南' else 'fu'].W; c = float(np.nanmean(RI(FL.AX, p['T'], bounds_error=False)(m['xy'][:, ::-1]))); lo, hi = np.nanmin(p['T']), np.nanmax(p['T']); a.contourf(K.GX, K.GY, p['T'], np.linspace(lo, hi, 24), cmap='RdYlBu_r', alpha=.4); a.contour(K.GX, K.GY, p['T'], np.arange(np.ceil(lo), hi), colors='#a34700', linewidths=1.1); a.contour(K.GX, K.GY, w, [1], colors='#0b4fb3', linewidths=2.6)
    for q, co, s, lw, l in ((m['xy'], '#111', '--', 3.6, '今の線'), (e['xy'], '#d0117a', '-', 4.8, f'今の線の平均気温の等温線({c:.1f} ℃)')): a.plot(*q.T, color='w', lw=lw + 2.6, zorder=4); a.plot(*q.T, color=co, ls=s, lw=lw, zorder=6 if s == '--' else 5, label=l)
    a.plot([], [], color='#0b4fb3', lw=2.6, label=f"{m['ty']}風 1 m/s の線"); a.plot([], [], color='#a34700', lw=1.1, label='等温線(1 ℃ごと)'); xy = RT.C['xy']; a.barbs(*xy.T, RT.C['U'][i] * 2, RT.C['V'][i] * 2, length=5.5, linewidth=.9, zorder=6)
    for (x, y), z in zip(xy, RT.C['T'][i]):
        if np.isfinite(z) and -108 < y < 60 and -78 < x < 78: a.text(x + 1.5, y + 2, f'{z:.1f}', fontsize=10.5, zorder=7, bbox=dict(boxstyle='round,pad=.08', fc='w', ec='none', alpha=.8))
    a.set(xlim=(-82, 82), ylim=(-112, 108), aspect='equal', xticks=[], yticks=[]); a.set_title(f"No.{NO[i]}  {t:%Y-%m-%d %-H時}", fontsize=19); a.legend(loc='upper left', fontsize=13.5, framealpha=1).set_zorder(20)
fig.savefig(sys.argv[5], dpi=58, facecolor='white')
