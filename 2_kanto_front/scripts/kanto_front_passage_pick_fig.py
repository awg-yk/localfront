"""寒冷前線が期間の途中で入る事例(event_front_passage.csv)の、熊谷の約700〜1000 m の移流を、入った時刻でそろえて並べた図。
使い方: python3 kanto_front_passage_pick_fig.py <data> <出力.png>"""
import sys
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D; from matplotlib.patches import Patch
from kanto_front_passage_kum import series
D, O = sys.argv[1:3]; H = pd.Timedelta('1h'); A = series(D).A; E = pd.read_csv(f'{D}/profile_events.csv', parse_dates=['start', 'end']).set_index('no'); F = pd.read_csv(f'{D}/event_front_passage.csv', parse_dates=['front_in']).set_index('event').front_in
n = ((F - E.start.reindex(F.index)) / H).astype(int); G = [('切る(前が6時間以上残る)', F.index[n >= 6]), ('外れる(前が6時間未満)', F.index[n < 6])]; L, R = -14, 10; k = [len(g) for _, g in G]
plt.rcParams.update({'font.family': 'IPAGothic', 'font.size': 14}); fig, ax = plt.subplots(1, 2, figsize=(15, 13.5), gridspec_kw=dict(left=.05, right=.985, top=.91, bottom=.05, wspace=.12))
for a, (t, I) in zip(ax, G):
    a.set_facecolor('white')
    for y, i in enumerate(I):
        for x in range(L, R):
            v = A.get(F[i] + x * H, np.nan)
            if v == v: a.barh(y, 1, left=x, height=.82, color='#EEEAE0' if abs(v) <= .05 else '#D9783C' if v > 0 else '#5082BE', alpha=1 if abs(v) <= .05 else min(1, .35 + abs(v) * .5), lw=0)
        s, e = -n[i], (E.end[i] - F[i]) / H + 1; a.plot([max(s, L), min(e, R)], [y + .41] * 2, color='#111', lw=2.4, solid_capstyle='butt'); a.plot([s] * 2, [y - .1, y + .5], color='#111', lw=2.4) if s >= L else a.text(L - .1, y, '◀', ha='right', va='center', fontsize=8)
    a.axvline(0, color='#C1121F', lw=3); a.set_ylim(max(k) - .3, -.7); a.set_xlim(L - .3, R); a.set_yticks(range(len(I))); a.set_yticklabels([f'{i}' for i in I], fontsize=11.5); a.set_title(f'{t}: {len(I)}事例', loc='left', fontsize=17, color='#14213D'); a.set_xticks(range(-12, R + 1, 3)); a.set_xlabel('前線が入った時刻からの時間'); [a.spines[q].set_visible(False) for q in ('top', 'right', 'left')]; a.tick_params(axis='y', length=0)
fig.legend(handles=[Patch(color='#D9783C', label='暖気移流'), Patch(color='#EEEAE0', label='ほとんどない'), Patch(color='#5082BE', label='寒気移流'), Line2D([], [], color='#111', lw=2.4, label='今の事例の期間(◀ = さらに前から)'), Line2D([], [], color='#C1121F', lw=3, label='前線が入った時刻')], ncol=5, loc='upper left', bbox_to_anchor=(.04, .985), frameon=False, fontsize=14)
fig.savefig(O, dpi=85, facecolor='white')
