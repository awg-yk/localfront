"""風速条件(>=5, >=10 m/s)付きの風向頻度の風配図。割合は、その期間の全10分値(静穏・欠測除く)に対する%。"""
import sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
O = sys.argv[1]
import os; FIG = sys.argv[2] if len(sys.argv) > 2 else os.path.join(O, '..', 'figures'); os.makedirs(FIG, exist_ok=True)
LAB = ['N','NNE','NE','ENE','E','ESE','SE','SSE','S','SSW','SW','WSW','W','WNW','NW','NNW']
SEAS3 = {'NDJF':[11,12,1,2],'MASO':[3,4,9,10],'MJJA':[5,6,7,8]}
th = np.deg2rad(np.arange(16)*22.5); THR=[5,10]; L=[]
for name in ['haneda','narita']:
    df = pd.read_pickle(f'{O}/{name}_clean.pkl'); d = df.dropna(subset=['wdir','ws']); k = (d.wdir/22.5).round().astype(int)%16
    sets = [('All', np.ones(len(d),bool))] + [(s, d.index.month.isin(ms)) for s,ms in SEAS3.items()]
    fig, axs = plt.subplots(2,4, figsize=(20,10.5), subplot_kw=dict(projection='polar'))
    for r,t in enumerate(THR):
        P = [np.bincount(k[m & (d.ws>=t).values], minlength=16)/m.sum()*100 for _,m in sets]; rmax = max(p.max() for p in P)*1.1
        for c,((lab,m),p) in enumerate(zip(sets,P)):
            ax = axs[r,c]; ax.bar(th, p, width=np.deg2rad(20), color='#cc6633' if t==10 else '#557799', alpha=.9)
            ax.set_theta_zero_location('N'); ax.set_theta_direction(-1); ax.set_ylim(0,rmax)
            ax.set_xticks(th[::2]); ax.set_xticklabels(LAB[::2], fontsize=9); ax.tick_params(axis='y', labelsize=7)
            n = (m & (d.ws>=t).values).sum()
            ax.set_title(f'{name}: {lab}, ws>={t} m/s\n(n={n:,}, {n/m.sum()*100:.1f}% of obs)', fontsize=10, pad=14)
            L.append(f'{name} {lab} ws>={t}: n={n} ({n/m.sum()*100:.1f}%), 上位: '+', '.join(f'{LAB[i]}:{p[i]:.2f}' for i in np.argsort(p)[::-1][:4]))
    fig.suptitle(f'{name}: wind rose for strong winds (% of all 10-min obs in each period, 16 points, from-direction)')
    fig.tight_layout(h_pad=4, rect=[0,0,1,0.95]); fig.savefig(f'{FIG}/dirfreq_rose_ws_{name}.png', dpi=90); plt.close(fig)
open(f'{O}/dirfreq_rose_ws.md','w').write('\n'.join(L)); print('\n'.join(L))
