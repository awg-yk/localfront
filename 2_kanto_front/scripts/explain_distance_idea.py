"""重み「F値 ÷ 距離」の線の考え方を、1つの時刻の実際の値で見せる図(計算の手順ではなく、考え方だけ)。使い方: python3 explain_distance_idea.py <hourly.pkl> <地点.csv> <data> <path.json> <時刻> <出力.png>"""
import sys, json
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator as RI
import kanto_grid as K, kanto_front_line as FL, kanto_line_method_compare as MC
plt.rcParams.update({'font.family': 'IPAGothic', 'font.size': 15}); C = MC.load(*sys.argv[1:4]); t = pd.Timestamp(sys.argv[5]); i = C['H'].get_loc(t); xy = C['xy']; F, V, U = (K.interp(xy, C[k][i], C['mask']) for k in 'TVU'); p = FL.prepare(F, V, U); T, H = p['T'], p['H']; q = (np.array(json.load(open(sys.argv[4]))[f'{t:%Y-%m-%d %H:%M}']) / 1000 - 2) * [K.KX, K.KY]; m = FL.lines(F, V, U, 0, pick=FL.picks(sys.argv[3])[t], move=False)[0]; v = RI(FL.AX, T, bounds_error=False); print(m['c'], v(q[:, ::-1]).round(1))
fig, ax = plt.subplots(1, 2, figsize=(16.5, 9.6), dpi=115); q = q if q[0, 0] < q[-1, 0] else q[::-1]; s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; J = [int(abs(s - s[-1] * f).argmin()) for f in (.1, .5, .9)]
for a, l, co, n in ((ax[0], m['xy'], '#111', f'今の線: 端から端まで同じ気温\n({m["c"]:.1f} ℃の等温線1本)'), (ax[1], q, '#d0021b', '新しい線: 何℃の等温線かを、場所ごとに\n近くのF値の強い所の気温で決める')):
    a.pcolormesh(K.GX, K.GY, np.where(H > 0, H, np.nan), cmap='Purples', vmin=0, vmax=5); c = a.contour(K.GX, K.GY, T, np.arange(-20, 35), colors='#a34700', linewidths=.9); a.clabel(c, fmt='%d', fontsize=12); a.plot(*l.T, color='white', lw=9, zorder=6); a.plot(*l.T, color=co, lw=5.5, zorder=7); a.set_title(n, fontsize=19); a.set_aspect('equal'); a.set_xlim(-80, 88); a.set_ylim(-100, 60); a.set_xticks([]); a.set_yticks([])
    for j in J:
        k = np.hypot(*(l - q[j]).T).argmin(); x, y = l[k]; z = float(v((y, x))); a.plot(x, y, 'o', ms=13, mfc='white', mec=co, mew=3, zorder=8); a.annotate(f'{z:.1f} ℃', (x, y), xytext=(x - 34, y + 20), fontsize=20, color=co, weight='bold', zorder=9, bbox=dict(fc='white', ec=co, boxstyle='round,pad=.25'), arrowprops=dict(arrowstyle='-', color=co, lw=1.5))
fig.text(.5, .015, f'No.1 {t:%Y年%-m月%-d日 %-H時}。紫 = F値が大きい所、茶 = 等温線(℃)', ha='center'); fig.tight_layout(rect=(0, .04, 1, 1)); fig.savefig(sys.argv[6], facecolor='white')
