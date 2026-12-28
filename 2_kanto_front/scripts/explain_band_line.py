"""前線ラインの引き方(等温線から±1 ℃の幅の中で、前線形成関数が強い所を通す。試し)を、1つの時刻で3つの段階に分けて描く説明の図。使い方: python3 explain_band_line.py <hourly.pkl> <地点.csv> <data> <時刻> <出力.png>"""
import sys
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import kanto_grid as K, kanto_front_line as FL, kanto_path_line_test as PL, kanto_line_method_compare as MC
plt.rcParams.update({'font.family': 'IPAGothic', 'font.size': 15}); C = MC.load(*sys.argv[1:4]); t = pd.Timestamp(sys.argv[4]); i = C['H'].get_loc(t); F, V, U = (K.interp(C['xy'], C[k][i], C['mask']) for k in 'TVU'); m = FL.lines(F, V, U, 0, pick=FL.picks(sys.argv[3])[t], move=False)[0]; p = FL.prepare(F, V, U); T, H, c = p['T'], p['H'], m['c']; q = PL.path(m['xy'], c, T, H)
fig, ax = plt.subplots(1, 3, figsize=(19, 8.9), dpi=130); X, Y = K.GX, K.GY; xy = C['xy']; hm = np.where(H > 0, H, np.nan)
for k, a in enumerate(ax):
    if k: im = a.pcolormesh(X, Y, hm, cmap='Purples', vmin=0, vmax=5, alpha=1 if k == 1 else .9, zorder=1)
    if k: a.contourf(X, Y, abs(T - c), [1, 99], colors='white', alpha=.82, zorder=2); a.contour(X, Y, T, [c - 1, c + 1], colors='#a34700', linewidths=2, linestyles='--', zorder=3)
    if k != 1: h = a.contour(X, Y, T, np.arange(-10, 30), colors='#a34700', linewidths=.9, alpha=.8, zorder=3); a.clabel(h, fmt='%d', fontsize=12)
    a.plot(*m['xy'].T, color='#111', lw=4 if k == 0 else 2, ls='-' if k == 0 else ':', zorder=5)
    if k == 2: a.plot(*q.T, color='white', lw=8, zorder=5); a.plot(*q.T, color='#c2187a', lw=5, zorder=6)
    a.barbs(*xy.T, C['U'][i] * 2, C['V'][i] * 2, length=6.5, linewidth=1.1, zorder=7, color='#222'); a.set_aspect('equal'); a.set_xlim(-92, 92); a.set_ylim(-125, 85); a.set_xticks([]); a.set_yticks([])
for a, s in zip(ax, (f'① 前線形成関数の合計が一番大きい\n等温線を1本選ぶ({c:.1f} ℃)', '② その等温線から±1 ℃の幅(茶の破線の間)を取る\n紫 = 前線形成関数が強い所', '③ 幅の中で、前線形成関数が強い所を\n通して両端を結ぶ(赤紫)= 不連続線')): a.set_title(s, fontsize=17)
fig.text(.5, .012, f'{t:%Y年%-m月%-d日 %-H時}。茶の細い線 = 等温線(1 ℃ごと)、矢羽根 = アメダスの風(長い羽 = 5 m/s、短い羽 = 2.5 m/s)、点線 = ①で選んだ等温線', ha='center'); fig.tight_layout(rect=(0, .04, 1, .985)); fig.savefig(sys.argv[5], facecolor='white')
