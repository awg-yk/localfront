"""論文の事例のうち、しきい値を決めるときに使っていない1990〜2000年代の事例と、拾えなかった事例の地図(気温・風・今の方法で引いた線)。
使い方: python3 kanto_paper_cases_fig.py <hourly.pkl> <stations.csv> <data> <viewer> <標高タイルのフォルダ> <kanto_longterm_lines.py の出力の頭> <出力.png> [slide]
  slide を付けると、1990年代の4事例の南関東だけをスライド用に大きな字で描く。"""
import sys, pickle
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import kanto_grid as K, kanto_front_line as FL, kanto_profile_runs as PR
from kanto_common import load_stations
from kanto_dem import load_dem
HP, SPT, D, VW, DEM, LG, OUT = sys.argv[1:8]; SL = len(sys.argv) > 8; plt.rcParams.update({'font.family': 'IPAGothic', 'font.size': 28 if SL else 15})
C = [('1990-12-14 13', 'Yoshikado ほか (1994)', 1), ('1993-12-01 06', '中田 (1995)', 1), ('1994-12-09 09', 'Seino ほか (2003)', 1), ('1996-12-05 06', 'Yoshikado (1998)', 1), ('2003-12-19 12', '菅原ほか (2008)', 0), ('2013-01-14 09', 'Hara ほか (2013)、大雪', 0)]
A = pickle.load(open(HP, 'rb')); S = load_stations(SPT); drop = {'那須烏山', '常陸大宮', '下館', '成田', '羽田', '辻堂'}; N = [n for n in S if n in A and n not in drop]; xy = K.station_xy(S, N); mask = K.make_mask(xy); th = PR.threshold(D)
Z, sea, px, py = load_dem(VW, DEM); fig, ax = plt.subplots(2, 2, figsize=(15.6, 12.8), gridspec_kw=dict(wspace=.03, hspace=.12, left=.005, right=.995, top=.95, bottom=.005)) if SL else plt.subplots(2, 3, figsize=(19, 14.6), gridspec_kw=dict(wspace=.04, hspace=.12)); bg = matplotlib.colors.ListedColormap(['#FFFFFF', '#E4EDF5'])
for a, (t, n, ok) in zip(ax.flat, C):
    t = pd.Timestamp(t + ':00'); r = pd.DataFrame({s: A[s].loc[t][['temp', 'ws', 'wd']] if t in A[s].index else np.nan for s in N}).T.astype(float)
    w = np.radians(r.wd); v = np.where(r.ws == 0, 0, -r.ws * np.cos(w)); u = np.where(r.ws == 0, 0, -r.ws * np.sin(w)); F, V, U = (K.interp(xy, q, mask) for q in (r.temp.values, v, u)); L = FL.lines(F, V, U, [th]); X, Y = np.meshgrid([px(q) for q in K.LON], [py(q) for q in K.LAT])
    a.imshow(sea, cmap=bg, interpolation='nearest'); im = a.pcolormesh(X, Y, F - np.nanmean(F), cmap='RdYlBu_r', vmin=-6, vmax=6, alpha=.75, shading='nearest', zorder=1); a.contour(sea, levels=[.5], colors='#5C6B7A', linewidths=.8, zorder=2)
    a.quiver([px(S[s][1]) if not isinstance(S[s], dict) else px(S[s]['lon']) for s in N], [py(S[s][0]) if not isinstance(S[s], dict) else py(S[s]['lat']) for s in N], u, v, scale=130, width=.0035, color='#22303F', zorder=4)
    for m in L: a.plot([px(q / K.KX + 140) for q in m['xy'][:, 0]], [py(q / K.KY + 36) for q in m['xy'][:, 1]], color='black', lw=8 if SL else 5, zorder=5)
    a.set_title(('' if SL else f'{n}\n') + f'{t.year}年{t.month}月{t.day}日 {t.hour}時' + ('' if SL else '  拾えた' if ok else '  拾えなかった'), color='#14213D' if ok else '#B3261E'); a.set_xticks([]); a.set_yticks([]); a.set_xlim(px(138.95), px(141.0)); a.set_ylim(py(34.88), py(36.36 if SL else 36.95)); print(t, [(round(m['len']), m['ty'], round(m['G'], 1), round(m['lat'], 2), round(m['lon'], 2)) for m in L], 'max G', round(float(np.nanmax(K.gradients(F)[0])), 1) if hasattr(K, 'gradients') else '')
if not SL: fig.colorbar(im, ax=ax, fraction=.02, pad=.015).set_label('気温(その時刻の関東平均との差、℃)')
fig.savefig(OUT, dpi=100, facecolor='white') if SL else fig.savefig(OUT, dpi=75, facecolor='white', bbox_inches='tight')
