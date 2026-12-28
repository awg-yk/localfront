"""20 km の重み付き平均の線(青)と、重みを「F値 ÷ 距離」にした線(赤)の比べの図。番号順に等間隔の12事例の、期間の真ん中の時刻(No.1 だけ、問題になった23時)。使い方: python3 explain_distance_line.py <hourly.pkl> <地点.csv> <data> <20 km の path.json> <F値 ÷ 距離 の path.json> <出力.png>"""
import sys, json
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import kanto_grid as K, kanto_front_line as FL, kanto_line_method_compare as MC
HP, SPT, D, P1, P2, O = sys.argv[1:7]; plt.rcParams.update({'font.family': 'IPAGothic', 'font.size': 14}); C = MC.load(HP, SPT, D); H, xy = C['H'], C['xy']; J = [json.load(open(p)) for p in (P1, P2)]; E = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end']); fig, ax = plt.subplots(3, 4, figsize=(21, 19.6), dpi=95)
for a, n in zip(ax.ravel(), np.linspace(1, len(E), 12).round().astype(int)):
    e = E[E.event == n].iloc[0]; hs = pd.date_range(e.start, e.end, freq='h'); t = hs[len(hs) // 2]; k = f'{t:%Y-%m-%d %H:%M}'
    if k not in J[1]: t = min((h for h in hs if f'{h:%Y-%m-%d %H:%M}' in J[1]), key=lambda h: abs(h - t)); k = f'{t:%Y-%m-%d %H:%M}'
    
    if n == 1: t = pd.Timestamp('2009-11-04 23:00'); k = '2009-11-04 23:00'
    i = H.get_loc(t); p = FL.prepare(*(K.interp(xy, C[q][i], C['mask']) for q in 'TVU')); a.pcolormesh(K.GX, K.GY, np.where(p['H'] > 0, p['H'], np.nan), cmap='Purples', vmin=0, vmax=10); c = a.contour(K.GX, K.GY, p['T'], np.arange(-20, 35), colors='#a34700', linewidths=.9); a.clabel(c, fmt='%d', fontsize=11); a.barbs(*xy.T, C['U'][i] * 2, C['V'][i] * 2, length=6.3, linewidth=1.1, color='#222', zorder=5)
    for j, co, lw in ((J[1], '#d0021b', 5.5), (J[0], '#1f6fd0', 2.6)):
        if k in j: q = (np.array(j[k]) / 1000 + [-2, -2]) * [K.KX, K.KY]; a.plot(*q.T, color='white', lw=lw + 2.5, zorder=6); a.plot(*q.T, color=co, lw=lw, zorder=7)
    a.set_title(f'No.{n} {t:%Y-%m-%d %-H時}', fontsize=16); a.set_aspect('equal'); a.set_xlim(-95, 95); a.set_ylim(-125, 95); a.set_xticks([]); a.set_yticks([])
fig.suptitle('赤 = 重みを「F値 ÷ 距離」にした線、青 = 20 kmだけの線。紫 = F値が大きい所、茶 = 等温線。事例は番号順に等間隔', fontsize=19); fig.tight_layout(rect=(0, 0, 1, .98)); fig.savefig(O, facecolor='white')
