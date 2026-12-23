"""図: 弱い風の向きをでたらめに変えたときの南風・東風成分の等値線の動き(上)と、等値線の引き方の比較(下)。
使い方: PYTHONPATH=.:<このフォルダ> python3 kanto_weak_wind_fig.py <hourly.pkl> <stations.csv> <data> <出力 png>"""
import sys
import numpy as np, pandas as pd
import kanto_grid as K, kanto_front_line_mid as FL, kanto_middle_line as MD, kanto_wind_level_test as WL
from kanto_line_weight_test import raw
from kanto_profile_events import is_boso
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from matplotlib.lines import Line2D; plt.rcParams['font.family'] = 'IPAGothic'
MD.setup(*sys.argv[1:4]); C = [('2009-12-30 20', '南', 6), ('2013-03-10 09', '南', 77), ('2023-12-21 07', '南', 326), ('2019-11-23 07', '東', 176)]; fig, ax = plt.subplots(2, 4, figsize=(20, 13)); g = lambda p: (p[:, 0] / K.KX + 140, p[:, 1] / K.KY + 36); x, y = g(MD.xy)
for j, (t, ty, no) in enumerate(C):
    t = pd.Timestamp(t + ':00'); T, V0, U0 = raw(t); F = K.interp(MD.xy, T, MD.mask); S = [(V0, U0)] * 3; comp = lambda V, U: K.interp(MD.xy, V if ty == '南' else -U, MD.mask); s = np.hypot(V0, U0)
    for i in (0, 1):
        a = ax[i, j]; a.pcolormesh(K.LON, K.LAT, F, cmap='RdYlBu_r', alpha=.35, shading='nearest'); a.contour(K.LON, K.LAT, np.ma.masked_invalid(F), levels=np.arange(-10, 30, 2), colors='#a34700', linewidths=.6); w = s < 2; a.quiver(x[~w], y[~w], U0[~w], V0[~w], scale=130, width=.0035, color='#111'); a.quiver(x[w], y[w], U0[w], V0[w], scale=130, width=.0035, color='#d0021b'); a.plot(x[w], y[w], 'o', ms=3, color='#d0021b')
        a.set_aspect(1 / np.cos(np.radians(36))); a.set_xlim(139.1, 140.95); a.set_ylim(35.0, 36.8); a.axis('off'); a.set_title(f'No.{no} {t:%Y-%m-%d %H}時({ty}の型)', fontsize=13); ct = lambda V, U, lv, c, lw, ls='-': a.contour(K.LON, K.LAT, np.ma.masked_invalid(comp(V, U)), levels=[lv], colors=[c], linewidths=lw, linestyles=ls)
        if i == 0:
            for k in range(12): ct(*WL.shake(S, np.random.default_rng(k))[1], 1.0, '#5fb57f', .8)
            ct(V0, U0, 1.0, '#0b5d2a', 2.6)
        else: ct(V0, U0, 1.0, '#0b5d2a', 1.6, '--'); ct(V0, U0, 1.5, '#1b5fc1', 1.8); ct(*WL.treat(S, 'zero'), 1.0, '#8a2be2', 2.6)
h = lambda c, lw, l, ls='-': Line2D([], [], color=c, lw=lw, label=l, ls=ls); ax[0, 0].legend(handles=[h('#0b5d2a', 2.6, '今の1.0 m/s'), h('#5fb57f', 1, '弱い風の向きを変えたとき(12回)')], loc='lower left', fontsize=10); ax[1, 0].legend(handles=[h('#0b5d2a', 1.6, '今の1.0 m/s', '--'), h('#1b5fc1', 1.8, '1.5 m/s'), h('#8a2be2', 2.6, '弱い風を0にして1.0 m/s')], loc='lower left', fontsize=10)
fig.suptitle('風の等値線は、弱い風(赤の地点、2 m/s 未満)の向きでどれだけ動くか。上 = 動き、下 = 引き方の比較(茶 = 2℃ ごとの等温線)', fontsize=16); fig.tight_layout(rect=(0, 0, 1, .97)); fig.savefig(sys.argv[4], dpi=85)
