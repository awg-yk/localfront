"""季節別の風向遷移行列(急変前→後)。"""
import sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
O = sys.argv[1]
import os; FIG = sys.argv[2] if len(sys.argv) > 2 else os.path.join(O, '..', 'figures'); os.makedirs(FIG, exist_ok=True)
LAB = ['N','NNE','NE','ENE','E','ESE','SE','SSE','S','SSW','SW','WSW','W','WNW','NW','NNW']
SEAS4 = {'DJF':[12,1,2],'MAM':[3,4,5],'JJA':[6,7,8],'SON':[9,10,11]}
SEAS3 = {'NDJF':[11,12,1,2],'MASO':[3,4,9,10],'MJJA':[5,6,7,8]}
def b16(a): return (np.round(np.asarray(a)/22.5).astype(int)) % 16

for name in ['haneda','narita']:
    ev = pd.read_csv(f'{O}/{name}_events.csv', parse_dates=['t'])
    ev['m'] = ev.t.dt.month; ev['b'] = b16(ev.before_dir); ev['a'] = b16(ev.after_dir)
    for SEAS,suf in [(SEAS3,'')]:
        for K,L,fs,sz in [(16,['N','NNE','NE','ENE','E','ESE','SE','SSE','S','SSW','SW','WSW','W','WNW','NW','NNW'],6,(24,6.6) if len(SEAS)==4 else (19,6.6))]:
            step = 360/K
            bk = (np.round(ev.before_dir/step).astype(int)) % K; ak = (np.round(ev.after_dir/step).astype(int)) % K
            fig, axs = plt.subplots(1,len(SEAS), figsize=sz)
            for ax,(sn,ms) in zip(axs, SEAS.items()):
                k = ev.m.isin(ms).values; M = np.zeros((K,K),int)
                for b,a in zip(bk[k], ak[k]): M[b,a]+=1
                ax.imshow(M, cmap='Blues'); ax.set_xticks(range(K)); ax.set_yticks(range(K))
                ax.set_xticklabels(L, fontsize=fs, rotation=90 if K==16 else 0); ax.set_yticklabels(L, fontsize=fs)
                ax.set_xlabel('after'); ax.set_ylabel('before'); ax.set_title(f'{sn} (n={k.sum()})')
                for i in range(K):
                    for j in range(K):
                        if M[i,j]: ax.text(j,i,M[i,j],ha='center',va='center',fontsize=fs,color='w' if M[i,j]>M.max()/2 else 'k')
            fig.suptitle(f'{name}: transition matrix (before -> after, {K} points, from-direction)'); fig.tight_layout()
            fig.savefig(f'{FIG}/transition_{name}{suf}.png', dpi=90); plt.close(fig)
