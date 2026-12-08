"""条件を含めない全10分値の風向頻度の風配図(16方位、%、風が吹いてくる向き)。"""
import sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
O = sys.argv[1]
import os; FIG = sys.argv[2] if len(sys.argv) > 2 else os.path.join(O, '..', 'figures'); os.makedirs(FIG, exist_ok=True)
LAB = ['N','NNE','NE','ENE','E','ESE','SE','SSE','S','SSW','SW','WSW','W','WNW','NW','NNW']
SEAS3 = {'NDJF':[11,12,1,2],'MASO':[3,4,9,10],'MJJA':[5,6,7,8]}
th = np.deg2rad(np.arange(16)*22.5)
fig, axs = plt.subplots(2,4, figsize=(20,10.5), subplot_kw=dict(projection='polar'))
for r,name in enumerate(['haneda','narita']):
    df = pd.read_pickle(f'{O}/{name}_clean.pkl'); d = df.dropna(subset=['wdir']); k = (d.wdir/22.5).round().astype(int)%16
    sets = [('All', np.ones(len(d),bool))] + [(s, d.index.month.isin(ms)) for s,ms in SEAS3.items()]
    P = [np.bincount(k[m], minlength=16)/m.sum()*100 for _,m in sets]; rmax = max(p.max() for p in P)*1.1
    for c,((lab,m),p) in enumerate(zip(sets,P)):
        ax = axs[r,c]; ax.bar(th, p, width=np.deg2rad(20), color='#557799', alpha=.9)
        ax.set_theta_zero_location('N'); ax.set_theta_direction(-1); ax.set_ylim(0,rmax)
        ax.set_xticks(th[::2]); ax.set_xticklabels(LAB[::2], fontsize=9); ax.tick_params(axis='y', labelsize=7)
        ax.set_title(f'{name}: {lab} (n={m.sum():,})', fontsize=11, pad=14)
fig.suptitle('Wind rose of all 10-min observations (% , 16 points, from-direction)')
fig.tight_layout(h_pad=3.5, rect=[0,0,1,0.95]); fig.savefig(f'{FIG}/dirfreq_rose.png', dpi=90)
