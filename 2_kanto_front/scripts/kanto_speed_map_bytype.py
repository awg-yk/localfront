"""暖気移流・停滞・寒気移流に分けた、場所ごとの速度・停滞の地図(明瞭な前線の事例、時別値、1時間の移動)。

分け方は kanto_speed_cells.py(格子ごとに各事例の移動速度を出し、±2 km/h で分ける)。
【地図】 0.05°のセルごと。暖気移流・寒気移流 = その分類の事例の速さの中央値(5事例以上のセル)、停滞 = 停滞した事例の数(10事例以上のセルを描く)。
出力: <data>/speed_map_bytype.csv、speed_map_bytype.md、<figures>/3_speed/speed_map_bytype_relief.png(背景は国土地理院の標高)
使い方: python3 kanto_speed_map_bytype.py <data> <figures> <viewer> <標高タイルのフォルダ>
"""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from kanto_speed_cells import cell_events, region_speed, REG, TYPES, JP
from kanto_dem import load_dem, draw_relief
plt.rcParams['font.family'] = 'IPAGothic'
D, Fg, VW, DEM = sys.argv[1:5]
P = cell_events(D); N = pd.read_csv(f'{D}/speed_spans.csv').event.nunique(); out = []
for ty in TYPES:
    c = P[P.type == ty].groupby(['lat', 'lon']).agg(n_events=('event', 'size'), value=('v', lambda x: x.abs().median())).reset_index()
    if ty == 'stall': c['value'] = c.n_events.astype(float)
    else: c = c[c.n_events >= 5]
    out.append(c.assign(type=ty))
C = pd.concat(out).rename(columns=dict(lat='clat', lon='clon')); C['value'] = C.value.round(2); C.to_csv(f'{D}/speed_map_bytype.csv', index=False)
sh = P.type.value_counts(normalize=True) * 100
md = [f'# 場所ごとの速度と停滞(格子ごとに各事例を分類、{N}事例)', '', '格子 × 事例の分類の割合: ' + '、'.join(f'{JP[t]} {sh[t]:.0f}%' for t in TYPES), '',
      '速さは、事例ごとの中央値の中央値(km/h)。停滞の割合は、その地域の格子 × 事例のうち停滞の割合。', '', '| 地域 | 暖気移流の速さ | 寒気移流の速さ | 停滞の割合 |', '|---|---|---|---|']
for nm, f in REG.items():
    a, r = region_speed(P, 'adv', f), region_speed(P, 'ret', f); q = P[f(P)]
    md.append(f'| {nm} | {a.median():.1f}({len(a)}事例) | {r.median():.1f}({len(r)}事例) | {(q.type == "stall").mean() * 100:.0f}% |')
s = C[C.type == 'stall'].nlargest(3, 'value'); md += ['', '停滞が多い格子: ' + '、'.join(f'{r.clat:.2f}°N {r.clon:.2f}°E({r.value:.0f}事例)' for r in s.itertuples()),
      '描いた格子の数と最小の速さ: ' + '、'.join(f'{JP[t]} {(C.type == t).sum()}セル、最小 {C[C.type == t].value.min():.1f} km/h' for t in ('adv', 'ret'))]
open(f'{D}/speed_map_bytype.md', 'w').write('\n'.join(md) + '\n'); print('\n'.join(md))

E, sea, px, py = load_dem(VW, DEM); x0, x1 = px(C.clon.min() - .1), px(C.clon.max() + .1); y0, y1 = py(C.clat.max() + .08), py(C.clat.min() - .08)
fig, axs = plt.subplots(1, 3, figsize=(16, 6.4), layout='constrained')
for a, t, cm, hi, lb in zip(axs, TYPES, ('Reds', 'Purples', 'Blues'), (10, C[C.type == 'stall'].value.max(), 10), ('速さ (km/h)', '停滞した事例の数', '速さ (km/h)')):
    draw_relief(a, E, sea); cmap, nr = plt.get_cmap(cm), plt.Normalize(0, hi)
    for r in C[C.type == t].itertuples():
        if t == 'stall' and r.value < 10: continue          # 地形が見えるように
        xa, xb, ya, yb = px(r.clon - .025), px(r.clon + .025), py(r.clat + .025), py(r.clat - .025)
        a.add_patch(plt.Rectangle((xa, ya), xb - xa, yb - ya, color=cmap(nr(r.value)), alpha=.75, lw=0))
    a.set_xlim(x0, x1); a.set_ylim(y1, y0); a.set_xticks([]); a.set_yticks([]); a.set_title(JP[t], fontsize=20)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=nr, cmap=cmap), ax=a, shrink=.8, extend='neither' if t == 'stall' else 'max'); cb.set_label(lb, fontsize=16); cb.ax.tick_params(labelsize=15)
fig.savefig(f'{Fg}/3_speed/speed_map_bytype_relief.png', dpi=160, facecolor='white', bbox_inches='tight', pad_inches=.08)
