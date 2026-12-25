"""スライド用: 総観規模の前線の形(熊谷の寒気の層の厚さと、上空へ向かう風向の回り)で、検出した事例をどう分けたかの図。
点 = 6時間以上の事例(外す前)。色 = 天気図などで見た判断(events_226_judged.csv、events_judged_new.csv)。使い方: python3 make_slide_synoptic.py <data> <出力 png>(860 × 560 で表示)"""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import kanto_profile_events as P
from kanto_profile_runs import flags
from kanto_profile_eval import events
plt.rcParams['font.family'] = 'IPAGothic'
D, OUT = sys.argv[1:3]; f = flags(D); t = pd.DatetimeIndex(P.front_lines(D)[0]); E = events((f.sea_cho | f.sea_tat).values & np.asarray(f.index.isin(t)), f.index, P.DUR); E = E.join(P.cold_types(D, f, E))
J = pd.read_csv(f'{D}/events_226_judged.csv', parse_dates=['start', 'end']); J = J[J.label.notna()]; X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); X = X[X.label.notna()]
def lab(a, b):
    s = ';'.join(q.label[(q.start <= b) & (q.end >= a)].str.cat(sep=';') for q in (J, X)); return '総観' if '総観規模の前線' in s and '局地前線' not in s else '局地' if '局地前線' in s.replace('局地前線ではない', '') else ''
E['lab'] = [lab(a, b) for a, b in zip(E.start, E.end)]; E['syn'] = E.ctype == 2; q = E[E.cold_share.notna() & E.turn.notna()]; print(len(E), '図の点', len(q)); print(pd.crosstab(E.lab, [E.syn, E.ctype == 1]))
INK, SUB = '#14213D', '#5B6573'; fig, a = plt.subplots(figsize=(8.6, 5.6)); fig.subplots_adjust(left=.14, right=.985, top=.9, bottom=.13); a.add_patch(plt.Rectangle((.5, -200), .56, 170, fc='#F6E9DF', lw=0, zorder=0))
r = np.random.default_rng(0).uniform(-.012, .012, len(q)); x = q.cold_share + r; c1 = q.ctype == 1
for m, c, s, l, z in (((q.lab == '') & ~c1, '#B9C2CD', 34, '未確認', 2), ((q.lab == '') & c1, '#B9C2CD', 34, None, 2), (q.lab == '局地', '#B9471A', 80, '局地前線と判断', 4), (q.lab == '総観', '#2F5D8A', 80, '総観規模の前線と判断', 4)):
    for k, mk in ((~c1, 'o'), (c1, '^')): a.scatter(x[m & k], q.turn[m & k], s=s, c=c, marker=mk, edgecolors='white', linewidths=.7, zorder=z)
    if l: a.scatter([], [], s=80, c=c, label=l)
a.scatter([], [], s=80, c='#5B6573', marker='^', label='CAD の形(外さない)')
a.text(1.045, -150, '総観規模の前線の形\n(CAD の形でなければ外す)', ha='right', va='center', fontsize=15.5, color=INK, linespacing=1.3); a.axhline(0, color='#C9CED6', lw=1, zorder=1)
a.set_xlim(-.03, 1.06); a.set_ylim(-180, 180); a.set_yticks([-180, -90, -30, 0, 90, 180]); a.set_xticks([0, .5, 1], ['0%', '50%', '100%']); a.tick_params(labelsize=14, colors=SUB, length=0); a.spines[['top', 'right']].set_visible(False)
a.set_xlabel('熊谷の冷たい層が 600 m 以上ある時刻の割合', fontsize=15, color=INK); a.set_ylabel('上空へ向かう風向の回り(°)\n負 = 反時計回り', fontsize=15, color=INK, linespacing=1.3)
a.legend(ncol=4, frameon=False, fontsize=13.5, loc='lower center', bbox_to_anchor=(.45, 1.0), handletextpad=.1, columnspacing=1.1); fig.savefig(OUT, dpi=200, facecolor='white')
