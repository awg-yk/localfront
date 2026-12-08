"""季節別の風向遷移行列(急変前→後)。"""
import sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
O = sys.argv[1]
LAB = ['N','NNE','NE','ENE','E','ESE','SE','SSE','S','SSW','SW','WSW','W','WNW','NW','NNW']
SEAS = {'DJF':[12,1,2],'MAM':[3,4,5],'JJA':[6,7,8],'SON':[9,10,11]}
def b16(a): return (np.round(np.asarray(a)/22.5).astype(int)) % 16

for name in ['haneda','narita']:
    ev = pd.read_csv(f'{O}/{name}_events.csv', parse_dates=['t'])
    ev['m'] = ev.t.dt.month; ev['b'] = b16(ev.before_dir); ev['a'] = b16(ev.after_dir)
    # 季節別 遷移行列(8方位へ集約して件数の少なさを緩和)
    def b8(a): return (np.round(np.asarray(a)/45).astype(int)) % 8
    L8 = ['N','NE','E','SE','S','SW','W','NW']
    fig, axs = plt.subplots(1,4, figsize=(20,5.2))
    for ax,(s,ms) in zip(axs, SEAS.items()):
        e = ev[ev.m.isin(ms)]; M = np.zeros((8,8),int)
        for b,a in zip(b8(e.before_dir), b8(e.after_dir)): M[b,a]+=1
        im = ax.imshow(M, cmap='Blues'); ax.set_xticks(range(8)); ax.set_yticks(range(8))
        ax.set_xticklabels(L8); ax.set_yticklabels(L8); ax.set_xlabel('after'); ax.set_ylabel('before'); ax.set_title(f'{s} (n={len(e)})')
        for i in range(8):
            for j in range(8):
                if M[i,j]: ax.text(j,i,M[i,j],ha='center',va='center',fontsize=7,color='w' if M[i,j]>M.max()/2 else 'k')
    fig.suptitle(f'{name}: transition matrix (before -> after, 8 points)'); fig.tight_layout()
    fig.savefig(f'{O}/transition_{name}.png', dpi=90); plt.close(fig)
