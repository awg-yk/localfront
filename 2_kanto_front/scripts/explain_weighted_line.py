"""F値の重み付き平均の線(平均の範囲 20 km。試し)の説明の図2枚。使い方: python3 explain_weighted_line.py <hourly.pkl> <地点.csv> <data> <viewer> <出力フォルダ>
weighted_line_how.png = 1つの時刻での引き方(F値 → 重み付き平均の気温 → 実際の気温と同じになる所)/ weighted_line_cases.png = 番号順に等間隔で選んだ事例の、期間の真ん中の時刻(線は kanto_weighted_line_test.py を範囲 20 で動かして書いた path.json、点線 = 今の線)"""
import sys, json
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import kanto_grid as K, kanto_front_line as FL, kanto_line_method_compare as MC
HP, SPT, D, VW, O = sys.argv[1:6]; plt.rcParams.update({'font.family': 'IPAGothic', 'font.size': 14}); C = MC.load(HP, SPT, D); H, xy = C['H'], C['xy']; PJ = json.load(open(f'{VW}/path.json')); PK = FL.picks(D); E = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end']); FL.LG = 20; X, Y = K.GX, K.GY
line = lambda t: (np.array(PJ[f'{t:%Y-%m-%d %H:%M}']) / 1000 + [138 - 140, 34 - 36]) * [K.KX, K.KY]


def fields(t):
    i = H.get_loc(t); F, V, U = (K.interp(xy, C[k][i], C['mask']) for k in 'TVU'); return i, F, V, U, FL.prepare(F, V, U)


def base(a, i, T, iso=True):
    if iso: c = a.contour(X, Y, T, np.arange(-20, 35), colors='#a34700', linewidths=.9); a.clabel(c, fmt='%d', fontsize=11)
    a.barbs(*xy.T, C['U'][i] * 2, C['V'][i] * 2, length=6.3, linewidth=1.1, color='#222', zorder=7); a.set_aspect('equal'); a.set_xlim(-95, 95); a.set_ylim(-125, 95); a.set_xticks([]); a.set_yticks([])


def red(a, q): a.plot(*q.T, color='white', lw=8, zorder=8); a.plot(*q.T, color='#d0021b', lw=4.8, zorder=9)


F_ = lambda a, H_, m: a.pcolormesh(X, Y, np.where(H_ > 0, H_, np.nan), cmap='Purples', vmin=0, vmax=m, zorder=0)
t = pd.Timestamp('2009-11-04 23:00'); i, F, V, U, p = fields(t); T, h = p['T'], p['H']; Z = FL.band_center(T, h); fig, ax = plt.subplots(1, 3, figsize=(20, 9.9), dpi=110)
im = F_(ax[0], h, 5); base(ax[0], i, T); fig.colorbar(im, ax=ax[0], orientation='horizontal', pad=.02, shrink=.8, label='F値(℃/100 km/時)'); ax[0].set_title('① F値を計算する(紫が濃いほど大きい)\n茶の線 = 気温の等温線', fontsize=17)
for x, y in ((62, 7), (-42, -62)): ax[0].add_patch(plt.Circle((x, y), 20, fill=False, ec='#1f6fd0', lw=2.5, zorder=8))
im = ax[1].pcolormesh(X, Y, Z, cmap='RdYlBu_r', vmin=-4, vmax=4, zorder=0); ax[1].contour(X, Y, Z, [0], colors='#d0021b', linewidths=2, linestyles='--'); base(ax[1], i, T, False); fig.colorbar(im, ax=ax[1], orientation='horizontal', pad=.02, shrink=.8, label='実際の気温 − まわりの平均の気温(℃)'); ax[1].set_title('② 場所ごとに、まわり約20 km(①の青い丸)の気温を\nF値で重み付けして平均し、実際の気温と比べる', fontsize=17)
im = F_(ax[2], h, 5); base(ax[2], i, T); red(ax[2], line(t)); m = FL.lines(F, V, U, 0, pick=PK[t], move=False)[0]; ax[2].plot(*m['xy'].T, color='#111', lw=2.4, ls=':', zorder=8); fig.colorbar(im, ax=ax[2], orientation='horizontal', pad=.02, shrink=.8, label='F値(℃/100 km/時)'); ax[2].set_title('③ 差が0で、F値が正の所が50 km以上続く線(赤)\n= 不連続線。黒の点線 = 今の線', fontsize=17)
fig.suptitle('20 kmの重み付き平均の線の引き方(No.1 2009年11月4日 23時)', fontsize=20); fig.tight_layout(rect=(0, 0, 1, .94)); fig.savefig(f'{O}/weighted_line_how.png', facecolor='white')
N = np.linspace(1, len(E), 12).round().astype(int); fig, ax = plt.subplots(3, 4, figsize=(21, 19.6), dpi=95)
for a, n in zip(ax.ravel(), N):
    e = E[E.event == n].iloc[0]; hs = pd.date_range(e.start, e.end, freq='h'); t = hs[len(hs) // 2]; i, F, V, U, p = fields(t); F_(a, p['H'], 10); base(a, i, p['T']); k = f'{t:%Y-%m-%d %H:%M}' in PJ
    if k: red(a, line(t))
    L = FL.lines(F, V, U, 0, pick=PK[t], move=False) if t in PK else []
    if L: a.plot(*L[0]['xy'].T, color='#111', lw=2.4, ls=':', zorder=8)
    a.set_title(f'No.{n} {t:%Y-%m-%d %-H時}' + ('' if k else '(この時刻は、どちらの線もなし)'), fontsize=16); print(n, t, k, bool(L))
fig.suptitle('20 kmの重み付き平均の線(赤)と今の線(黒の点線)。紫 = F値が大きい所、茶 = 等温線。事例は番号順に等間隔、時刻は期間の真ん中', fontsize=19); fig.tight_layout(rect=(0, 0, 1, .98)); fig.savefig(f'{O}/weighted_line_cases.png', facecolor='white')
