"""図: 風から作る指標の地図。茶 = 等温線(太線 = 真ん中の気温)、黒 = 今の前線ライン。使い方: kanto_wind_index_test.py と同じ順で <hourly.pkl> <stations.csv> <data> <出力 png>"""
import sys
import numpy as np, pandas as pd
import kanto_grid as K, kanto_middle_line as MD, kanto_wind_index_test as W
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams['font.family'] = 'IPAGothic'
MD.setup(*sys.argv[1:4]); C = [('2009-12-30 20', '南', 6), ('2013-03-10 09', '南', 77), ('2023-12-21 07', '南', 326), ('2019-11-23 07', '東', 176)]; SH = [(1, '今: 風の成分 [m/s]', -6, 6, 'BrBG'), (2, '風速 [m/s]', 0, 7, 'YlGnBu'), (3, '3時間で動いた距離 [km]', 0, 70, 'YlGnBu'), (4, '風の変わり目の強さ [(m/s)/100km]', 0, 25, 'Purples'), (5, '収束 [(m/s)/100km]', 0, 20, 'Purples'), (6, '前線形成 [℃/100km/時]', 0, 8, 'Purples')]
fig, ax = plt.subplots(4, 6, figsize=(24, 21)); g = lambda p: (p[:, 0] / K.KX + 140, p[:, 1] / K.KY + 36); x, y = g(MD.xy)
for i, (t, ty, no) in enumerate(C):
    F, S, P, J, ty, m, T0 = W.sections(pd.Timestamp(t + ':00'), ty); Z = W.fields(F, S, ty)
    for j, (k, nm, a0, a1, cm) in enumerate(SH):
        a = ax[i, j]; z = Z[k] * (100 if k == 6 else 1); im = a.pcolormesh(K.LON, K.LAT, z, cmap=cm, vmin=a0, vmax=a1, alpha=.8, shading='nearest'); a.contour(K.LON, K.LAT, np.ma.masked_invalid(F), levels=np.arange(-10, 30, 2), colors='#a34700', linewidths=.6); a.contour(K.LON, K.LAT, np.ma.masked_invalid(F), levels=[T0], colors='#a34700', linewidths=2.4); a.plot(*g(m['xy']), color='#111', lw=2.4); a.quiver(x, y, S[2][1], S[2][0], scale=130, width=.0035)
        a.set_aspect(1 / np.cos(np.radians(36))); a.set_xlim(139.1, 140.95); a.set_ylim(35.0, 36.8); a.axis('off'); a.set_title((f'No.{no} {t}時 ' if j == 0 else '') + nm, fontsize=11)
        if i == 3: fig.colorbar(im, ax=ax[:, j], orientation='horizontal', fraction=.02, pad=.01)
fig.savefig(sys.argv[4], dpi=70, bbox_inches='tight')
