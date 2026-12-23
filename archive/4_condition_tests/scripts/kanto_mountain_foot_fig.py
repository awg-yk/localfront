"""図: 山すそに沿った線(使わない)と、山すそまで届いた前線(残す)の例。使い方(2_kanto_front/scripts で): python3 <このファイル> <viewer> <山までの距離 dist.npz> <前の viewer のコマ(除く線が入っているもの)> <出力.png>"""
import json, sys
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'IPAGothic'
V, DI, OLD, OUT = sys.argv[1:5]; M = json.load(open(V + '/events.json')); lon, lat, C, st = np.array(M['lon']), np.array(M['lat']), np.array(M['cells']), M['st']; S = np.load(DI)['S'][::8, ::8]; Z = 2 ** M['zoom']
lo = (np.arange(0, M['w'], 8) / 256 + M['tx0']) / Z * 360 - 180; la = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * (np.arange(0, M['h'], 8) / 256 + M['ty0']) / Z))))
EX = [(OLD, 445, '2021-11-24 22:00', '使わない'), (OLD, 414, '2017-01-28 02:00', '使わない'), (V, 51, '2012-03-31 03:00', '残す'), (V, 192, '2020-03-28 02:00', '残す')]
fig, A = plt.subplots(1, 4, figsize=(18, 6.6))
for a, (d, i, t, s) in zip(A, EX):
    f = next(f for f in json.load(open(f'{d}/ev_{i}.json'))['frames'] if f['t'] == t); g = np.full((len(lat), len(lon)), np.nan); g[C[:, 0], C[:, 1]] = [np.nan if v is None else v / 10 for v in f['g']]
    p = a.pcolormesh(lon, lat, g, cmap='RdYlBu_r', shading='nearest', alpha=.8); a.contour(lo, la, S, levels=[200], colors='#444', linewidths=1); col = '#B9471A' if s == '使わない' else '#111'
    for l in f['lines']: q = np.array(l['p']); a.plot(q[:, 0], q[:, 1], color=col, lw=4, ls='--' if s == '使わない' else '-')
    for k, w, r in zip(st, f['ws'], f['wd']):
        if w is not None and r is not None: r = np.radians(r); a.quiver(k['lon'], k['lat'], -np.sin(r) * w / 10, -np.cos(r) * w / 10, scale=70, width=.006)
    j = [k['n'] for k in st].index('熊谷'); a.plot(139.38, 36.15, 's', color='#ff5000', ms=9, mec='w'); a.annotate(f"熊谷 {f['T'][j] / 10:.1f}℃", (139.38, 36.15), (6, 8), textcoords='offset points', fontsize=14, bbox=dict(fc='w', ec='none', alpha=.8, pad=1.5))
    a.set_xlim(139, 141); a.set_ylim(34.9, 36.9); a.set_aspect(1.235); a.set_xticks([]); a.set_yticks([]); a.set_title(f'{s}: No.{i}\n{t[:-3]}時', fontsize=17, color=col); fig.colorbar(p, ax=a, orientation='horizontal', pad=.02, shrink=.8).set_label('気温(℃)', fontsize=12)
fig.text(.5, .015, '左の2つ: 熊谷が線の暖かい側に入る(山と平野の気温差)。右の2つ: 熊谷が冷たい側に残る(南風が山すそまで届いた前線)。灰色の線 = 標高200 m、矢印 = 風', ha='center', fontsize=14); plt.subplots_adjust(left=.01, right=.99, top=.9, bottom=.07, wspace=.04); fig.savefig(OUT, dpi=90)
