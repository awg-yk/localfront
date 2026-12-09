"""急変の前後の風向は「ふつうの風向」に比べてどれだけ出やすいか(相対頻度比)。

使い方: python3 dir_enrichment.py <データフォルダ(out/data)> [<PNG出力先>]

目的: 急変後の風向が北北西に多い、などの結果が「その季節にもともと多い風向だから」なのか、
      「急変で特に出やすい風向だから」なのかを切り分ける。
計算(地点・季節ごと、16方位それぞれ):
    比 = (急変事例のうち、その方位の割合) ÷ (同じ季節の全10分値のうち、その方位の割合)
    - 急変後の風向: 比較相手は「10分平均風速が5 m/s以上の観測」(急変後の条件にそろえる)
    - 急変前の風向: 比較相手は「全観測」(急変前には風速の条件がないため)
    比 > 1: ふつうより急変で出やすい方位、比 < 1: 出にくい方位。
    縦軸は対数(2倍と1/2倍が同じ長さに見える)。急変の件数が3件未満の方位は不安定なので描かない。
季節: 急変は開始時刻の月、比較相手は観測時刻の月で DJF / MAM / JJA / SON に分ける。
出力: dir_enrichment.png、dir_enrichment.md(数値)
"""
import sys, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

O = sys.argv[1]
FIG = sys.argv[2] if len(sys.argv) > 2 else os.path.join(O, '..', 'figures')
os.makedirs(FIG, exist_ok=True)
LAB = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE', 'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW']
SEAS4 = {'DJF': [12, 1, 2], 'MAM': [3, 4, 5], 'JJA': [6, 7, 8], 'SON': [9, 10, 11]}
MIN_N = 3          # これ未満の件数の方位は描かない
b16 = lambda a: (np.round(np.asarray(a) / 22.5).astype(int)) % 16   # 角度 → 16方位の番号

fig, axs = plt.subplots(2, 4, figsize=(25, 9), sharey=True); L = []
for r, name in enumerate(['haneda', 'narita']):
    df = pd.read_pickle(f'{O}/{name}_clean.pkl').dropna(subset=['wdir', 'ws'])
    kc = b16(df.wdir.values)                                   # 全観測の方位番号
    ev = pd.read_csv(f'{O}/{name}_events.csv', parse_dates=['t'])
    for c, (sn, ms) in enumerate(SEAS4.items()):
        mo = df.index.month.isin(ms)                           # この季節の観測
        clim_all = np.bincount(kc[mo], minlength=16) / mo.sum()                     # 全観測の方位割合
        strong = mo & (df.ws.values >= 5)
        clim_5 = np.bincount(kc[strong], minlength=16) / strong.sum()               # 5 m/s以上の方位割合
        e = ev[ev.t.dt.month.isin(ms)]
        nb = np.bincount(b16(e.before_dir), minlength=16); na = np.bincount(b16(e.after_dir), minlength=16)
        rb = (nb / len(e)) / clim_all; ra = (na / len(e)) / clim_5                    # 相対頻度比
        rb = np.where(nb >= MIN_N, rb, np.nan); ra = np.where(na >= MIN_N, ra, np.nan)
        ax = axs[r, c]; x = np.arange(16)
        ax.bar(x - .2, rb, .4, color='#4477aa', label='before (vs all obs)')
        ax.bar(x + .2, ra, .4, color='#cc6633', label='after (vs obs >= 5 m/s)')
        ax.axhline(1, color='k', lw=.8)
        ax.set_yscale('log'); ax.set_ylim(0.1, 40)
        ax.set_xticks(x); ax.set_xticklabels(LAB, rotation=90, fontsize=8)
        ax.set_title(f'{name}: {sn} (n={len(e)})', fontsize=11)
        if c == 0: ax.set_ylabel('ratio to climatology (log)')
        if r == 0 and c == 0: ax.legend(fontsize=8)
        top = lambda v, n: ', '.join(f'{LAB[i]}:{v[i]:.1f}({n[i]})' for i in np.argsort(-np.nan_to_num(v))[:3])
        L.append(f'{name} {sn} n={len(e)}  後で出やすい: {top(ra, na)}  /  前で出やすい: {top(rb, nb)}')
fig.suptitle('How much more often each direction appears before/after a wind shift than usual (ratio, log scale; bars hidden if count < 3)')
fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(f'{FIG}/dir_enrichment.png', dpi=90)
open(f'{O}/dir_enrichment.md', 'w').write('\n'.join(L)); print('\n'.join(L))
