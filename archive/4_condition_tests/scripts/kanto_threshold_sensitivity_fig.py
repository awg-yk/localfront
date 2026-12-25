"""kanto_threshold_sensitivity.py の表を図にする。使い方: python3 <このファイル> <threshold_sensitivity.csv> <出力 png>"""
import sys
import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'IPAGothic'
O = pd.read_csv(sys.argv[1]).drop_duplicates(['風', '傾度', 'FF']); O['keep'] = O.事例 - O.新しい; a = O[(O.傾度 == 20) & (O.FF == 1)].sort_values('風'); b = O[(O.風 == 5) & (O.FF == 1)].sort_values('傾度'); c = O[(O.風 == 5) & (O.傾度 == 20)].sort_values('FF', ascending=False)
a = a.sort_values('風', ascending=False); INK, SUB, G, C1, C2 = '#0b0b0b', '#52514e', '#e1e0d9', '#257de0', '#f47230'
P = [('① 海からの風の下限(m/s以上)', a, [f'{x} m/s' for x in a.風], 5, '風'), ('② 温度傾度(上位何%まで)', b, [f'上位{x}%' for x in b.傾度], 20, '傾度'), ('③ 前線形成関数の下限(℃/100 km/時)', c, [f'{x:g}' for x in c.FF], 1, 'FF')]
fig, ax = plt.subplots(3, 1, figsize=(11, 10.4), gridspec_kw=dict(height_ratios=[len(p[1]) for p in P], hspace=.42)); fig.subplots_adjust(left=.13, right=.98, top=.86, bottom=.05)
for x, (t, d, lab, base, col) in zip(ax, P):
    y = range(len(d)); x.barh(y, d.keep, .62, color=C1, label='今の条件でも検出される事例', edgecolor='white', lw=2); x.barh(y, d.新しい, .62, left=d.keep, color=C2, label='新しく加わる事例', edgecolor='white', lw=2)
    for i, r in enumerate(d.itertuples()):
        x.text(r.事例 + 5, i, f'{r.事例}', va='center', fontsize=13, color=INK, bbox=dict(facecolor='white', edgecolor='none', pad=1.5))
        for X, s in ((495, f'{r.確認済み}/44'), (575, f'{r.違う10}/10'), (655, f'{r.CAD85}/85')): x.text(X, i, s, va='center', ha='center', fontsize=13, color=INK)
    x.set_yticks(list(y), [s + ('(今)' if v == base else '') for s, v in zip(lab, d[col])], fontsize=13, color=INK); x.invert_yaxis(); x.set_xlim(0, 700); x.set_xticks([0, 100, 200, 300, 400]); x.tick_params(length=0, axis='both', labelcolor=INK); x.tick_params(axis='x', labelsize=11, labelcolor=SUB); x.set_axisbelow(True)
    for v in (100, 200, 300, 400): x.plot([v, v], [-.5, len(d) - .5], color=G, lw=.8, zorder=0)
    for s in x.spines.values(): s.set_visible(False)
    x.set_title(t, loc='left', fontsize=15, color=INK, weight='bold', pad=22)
    for X, s in ((495, '確認済みの前線'), (575, '前線でない'), (655, 'CAD')): x.text(X, -.62, s, ha='center', va='bottom', fontsize=11, color=SUB)
    x.text(0, -.62, '事例数', va='bottom', fontsize=11, color=SUB)
fig.suptitle('数字を1つずつ変えたときの事例数(長さ50 km・6時間は固定)', x=.02, y=.985, ha='left', fontsize=18, color=INK, weight='bold'); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc='upper left', bbox_to_anchor=(.012, .955), ncol=2, frameon=False, fontsize=13)
fig.savefig(sys.argv[2], dpi=150, facecolor='white')
