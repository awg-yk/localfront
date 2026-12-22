"""スタート地点の格子で数えた速度の地図を、1時間と3時間で比べる図。入力は kanto_speed_window_test.py の出力。
使い方: 2_kanto_front/scripts/ で PYTHONPATH=. python3 <これ> <点ごとの速度.pkl> <標高タイル> <出力.png>"""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import kanto_grid as K
from kanto_dem import load_dem, draw_relief
plt.rcParams['font.family'] = 'IPAGothic'; INK = '#13213C'
P = pd.read_pickle(sys.argv[1]); P['lon'] = (np.round((P.x / K.KX + 140) / .05) * .05).round(2); P['lat'] = (np.round((P.y / K.KY + 36) / .05) * .05).round(2)
c = P.groupby(['w', 'lat', 'lon', 'event', 't']).v.median().groupby(['w', 'lat', 'lon', 'event']).median().reset_index(); c['type'] = np.where(c.v >= 2, 'adv', np.where(c.v <= -2, 'ret', 'stall'))
E, sea, px, py = load_dem('../viewer', sys.argv[2]); fig, ax = plt.subplots(2, 3, figsize=(16, 12.2), layout='constrained')
for r, w in enumerate((3, 1)):
    for i, (t, cm, hi, nm) in enumerate((('adv', 'Reds', 10, '暖気移流の速さ'), ('stall', 'Purples', 64, '停滞した事例の数'), ('ret', 'Blues', 10, '寒気移流の速さ'))):
        x = ax[r, i]; z = c[(c.w == w) & (c.type == t)].groupby(['lat', 'lon']).v.agg(n='size', m=lambda q: q.abs().median()).reset_index(); z = z[z.n >= (10 if t == 'stall' else 5)]
        draw_relief(x, E, sea); cmap, nr = plt.get_cmap(cm), plt.Normalize(0, hi)
        for la, lo, v in zip(z.lat, z.lon, z.n if t == 'stall' else z.m): x.add_patch(plt.Rectangle((px(lo - .025), py(la + .025)), px(lo + .025) - px(lo - .025), py(la - .025) - py(la + .025), color=cmap(nr(v)), alpha=.75, lw=0))
        x.set_xlim(px(138.9), px(140.95)); x.set_ylim(py(34.9), py(36.85)); x.set_xticks([]); x.set_yticks([])
        if r == 0: x.set_title(nm, fontsize=24, color=INK)
        else: cb = fig.colorbar(plt.cm.ScalarMappable(norm=nr, cmap=cmap), ax=ax[:, i], location='bottom', shrink=.85, extend='neither' if t == 'stall' else 'max', aspect=28); cb.ax.tick_params(labelsize=16); cb.set_label('事例' if t == 'stall' else 'km/h', fontsize=17)
        if i == 0: x.set_ylabel(f'{w}時間の移動', fontsize=24, color=INK, labelpad=12)
fig.savefig(sys.argv[3], dpi=100, facecolor='white')
