"""条件を含めない全10分値の風向頻度分布(16方位、%)。静穏・欠測は除く。"""
import sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
O = sys.argv[1]
LAB = ['N','NNE','NE','ENE','E','ESE','SE','SSE','S','SSW','SW','WSW','W','WNW','NW','NNW']
SEAS3 = {'NDJF':[11,12,1,2],'MASO':[3,4,9,10],'MJJA':[5,6,7,8]}
fig, axs = plt.subplots(2,4, figsize=(22,8), sharey=False); L=[]
for r,name in enumerate(['haneda','narita']):
    df = pd.read_pickle(f'{O}/{name}_clean.pkl'); d = df.dropna(subset=['wdir']); k = (d.wdir/22.5).round().astype(int)%16
    sets = [('All', np.ones(len(d),bool))] + [(s, d.index.month.isin(ms)) for s,ms in SEAS3.items()]
    ymax = 0
    for c,(lab,m) in enumerate(sets):
        cnt = np.bincount(k[m], minlength=16); p = cnt/cnt.sum()*100; ymax = max(ymax,p.max())
        ax = axs[r,c]; ax.bar(range(16), p, color='#557799'); ax.set_xticks(range(16)); ax.set_xticklabels(LAB, rotation=90, fontsize=8)
        for i,v in enumerate(p): ax.text(i, v, f'{v:.1f}', ha='center', va='bottom', fontsize=6)
        ax.set_title(f'{name}: {lab} (n={cnt.sum():,})'); ax.set_ylabel('% of 10-min obs')
        L.append(f'{name} {lab} n={cnt.sum()}: ' + ', '.join(f'{a}:{v:.1f}' for a,v in zip(LAB,p)))
    for c in range(4): axs[r,c].set_ylim(0, ymax*1.15)
fig.tight_layout(); fig.savefig(f'{O}/dirfreq.png', dpi=90)
open(f'{O}/dirfreq.md','w').write('\n'.join(L)); print('\n'.join(L))
