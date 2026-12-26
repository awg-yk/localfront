"""熊谷の上空の風(矢羽根)と、約700→1000 m の移流の符号(赤 = 暖気移流、青 = 寒気移流)の時系列。総観規模の寒冷前線が入った時刻(event_front_passage.csv)を決めた図。
使い方: python3 kanto_front_passage_fig.py <data> <viewer/events.json> <出力.png> <番号...>"""
import sys, json
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from kanto_front_passage_kum import series
D, V, O = sys.argv[1:4]; I = [int(x) for x in sys.argv[4:]]; H = pd.Timedelta('1h')
P = pd.read_csv(f'{D}/profile_hourly.csv.gz', index_col=0, parse_dates=True); Z = series(D); M = {e['id']: e for e in json.load(open(V))['events']}; F = pd.read_csv(f'{D}/event_front_passage.csv', parse_dates=['front_in']).set_index('event').front_in
plt.rcParams.update({'font.family': 'IPAGothic', 'font.size': 15}); fig, ax = plt.subplots(len(I), 1, figsize=(17, 3.3 * len(I)), gridspec_kw=dict(hspace=.42, left=.065, right=.985, top=.955, bottom=.03))
for a, i in zip(np.atleast_1d(ax), I):
    s = pd.Timestamp(M[i]['start']); n = M[i]['dur']; T = pd.date_range(s - 3 * H, s + (n + 5) * H, freq='h')
    for x, t in enumerate(T):
        v = Z.A.get(t, np.nan)
        if v == v: a.axvspan(x - .5, x + .5, color='#D9905F' if v > .05 else '#7FA6CF' if v < -.05 else '#EEEAE0', alpha=min(1, .35 + abs(v) * .35) if abs(v) > .05 else 1, lw=0)
        if t not in P.index: continue
        r = P.loc[t]
        for y, (u, w) in enumerate([(r.sfc_u, r.sfc_v)] + [(r[f'kum_u{z}'], r[f'kum_v{z}']) for z in (300, 600, 900, 1200, 1500)]):
            if u == u: a.barbs(x, y, u, w, length=6.5, lw=1.3, zorder=3, color='#14213D', barb_increments=dict(half=2.5, full=5, flag=25))
    x0 = 3; a.plot([x0 - .5, x0 + n - .5], [-.8, -.8], color='black', lw=7, solid_capstyle='butt'); q = (F[i] - T[0]) / H - .5; a.axvline(q, color='#C1121F', lw=4); a.text(q + .1, 5.72, f'{F[i].day}日{F[i].hour}時に前線が入る', color='#C1121F', fontsize=17, va='bottom')
    a.set_title(f'No.{i}  {s:%Y年%-m月%-d日}', loc='left', fontsize=18, color='#14213D'); a.set_yticks(range(6)); a.set_yticklabels(['地上', '400 m', '700 m', '1000 m', '1300 m', '1600 m']); a.set_ylim(-1, 5.7); a.set_xlim(-.5, len(T) - .5); k = [x for x, t in enumerate(T) if t.hour % 3 == 0]; a.set_xticks(k); a.set_xticklabels([f'{T[x].day}日{T[x].hour}時' if T[x].hour == 0 or x == k[0] else f'{T[x].hour}時' for x in k])
fig.savefig(O, dpi=75, facecolor='white')
