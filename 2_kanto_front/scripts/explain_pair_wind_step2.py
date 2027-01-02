"""条件②の風の段階2(風が食い違うか)の説明図(2027-01-02、ユーザーの質問)。2地点の風を、結ぶ線に沿う成分と直角な成分に分けて描く。計算は kanto_pair_count.counted と同じ
使い方: python3 explain_pair_wind_step2.py <hourly.pkl> <地点.csv> <出力png>"""
import sys, pickle
HP, SPT, OUT = sys.argv[1:4]; sys.argv = ['x', '', '', '', '', 'D']
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import kanto_grid as K
from kanto_common import load_stations
plt.rcParams['font.family'] = 'IPAGothic'; P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = np.asarray(K.station_xy(S, N), float); nm = [n.split('（')[0] for n in N]
W16 = '北 北北東 北東 東北東 東 東南東 南東 南南東 南 南南西 南西 西南西 西 西北西 北西 北北西'.split(); OR, GR, INK = '#D0661A', '#2F7F78', '#14213D'
fig, ax = plt.subplots(1, 3, figsize=(16.5, 7.6))
for a, (ttl, A, B, t, la, lb) in zip(ax, (('ぶつかる → 数える', '土浦', '下館', '2016-01-18 10:00', (3, 17), (0, 16)), ('低気圧性にすれ違う → 数える', '木更津', '横浜', '2020-02-17 04:00', (0, -58), (0, 18)), ('どちらでもない → 数えない', '横芝光', '茂原', '2016-02-20 20:00', (-62, 16), (-58, -58)))):
    i, j = nm.index(A), nm.index(B); e = xy[j] - xy[i]; e /= np.hypot(*e); p = np.array([e[1], -e[0]]); o = []   # e = 暖かい側 → 冷たい側、p = その右
    for k, c, q in ((i, '#C8321F', -e * 5), (j, '#2F5D8A', e * 5)):
        z = P[N[k]].loc[pd.Timestamp(t)]; w = -z.ws * np.array([np.sin(np.radians(z.wd)), np.cos(np.radians(z.wd))]); u, v = w @ e, w @ p; o.append((u, v)); ar = lambda d, col, lw: np.hypot(*d) > .25 and a.annotate('', xy=q + d, xytext=q, arrowprops=dict(arrowstyle='-|>', color=col, lw=lw, mutation_scale=24, shrinkA=0, shrinkB=0), zorder=5)
        for d in (u * e, v * p): a.plot(*zip(q + d, q + w), color='#9AA5B1', lw=1.3, ls=(0, (4, 3)), zorder=2)
        ar(w, INK, 2.2); ar(u * e, OR, 5); ar(v * p, GR, 5); a.scatter(*q, s=330, color=c, edgecolor='w', lw=2, zorder=6)
        a.annotate(f'{nm[k]} {z.temp:.1f} ℃\n{W16[int(round(z.wd / 22.5)) % 16]} {z.ws:.1f} m/s', q, xytext=la if k == i else lb, textcoords='offset points', ha='left' if k == i and la[0] > 0 else 'center', fontsize=16, color=c, zorder=7)
    (u1, v1), (u2, v2) = o; a.plot(*zip(-e * 5, e * 5), color='#C9D1DA', lw=9, zorder=1); side = lambda v: '0' if abs(v) < .05 else f'{"右" if v > 0 else "左"}へ {abs(v):.1f}'; d = u1 - u2; sl = v1 > 1e-9 and v2 < 1e-9; f = lambda x: f'{x:+.1f}'.replace('-', '−')
    a.set_title(ttl, fontsize=21, color=INK, pad=12); a.set_aspect('equal'); a.set_xlim(-10.5, 10.5); a.set_ylim(-10.5, 10.5); a.set_xticks([]); a.set_yticks([]); a.set_facecolor('#FCFBF8')
    a.text(0, -.03, f'冷たい側へ向かう風(橙): 暖 {f(u1)}、冷 {f(u2)}\n　差 = {f(d)} → {"ぶつかる" if d > 1e-9 else "ぶつからない"}', transform=a.transAxes, va='top', fontsize=16.5, color=OR, linespacing=1.5)
    a.text(0, -.155, f'直角な風(緑): 暖 {side(v1)}、冷 {side(v2)}\n　→ {"低気圧性にすれ違う" if sl else "低気圧性にすれ違わない"}', transform=a.transAxes, va='top', fontsize=16.5, color=GR, linespacing=1.5); print(A, B, [[round(float(x), 2) for x in y] for y in o], round(float(d), 2), sl)
fig.text(.5, .985, '黒 = 実際の風、灰色の太線 = 2地点を結ぶ線、赤い丸 = 暖かい側、青い丸 = 冷たい側。右・左は、暖かい側から冷たい側を見た向き(m/s)', ha='center', va='top', fontsize=15, color='#3D4757')
fig.subplots_adjust(left=.02, right=.98, top=.885, bottom=.215, wspace=.06); fig.savefig(OUT, dpi=110, facecolor='white')
