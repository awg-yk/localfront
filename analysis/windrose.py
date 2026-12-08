"""月別の風向(急変前・後)の風配図と、季節別の遷移行列。"""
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
    th = np.deg2rad(np.arange(16)*22.5)
    pct = {}
    for m in range(1,13):
        s = ev[ev.m==m]; n = max(len(s),1)
        pct[m] = (np.bincount(s.b,minlength=16)/n*100, np.bincount(s.a,minlength=16)/n*100, len(s))
    rmax = max(max(v[0].max(), v[1].max()) for v in pct.values())*1.05
    fig, axs = plt.subplots(4, 6, figsize=(18,13), subplot_kw=dict(projection='polar'))
    for m in range(1,13):
        blk = (m-1)//6; col = (m-1)%6
        for k,(row,color,tag) in enumerate([(blk*2,'#4477aa','before'),(blk*2+1,'#cc6633','after')]):
            ax = axs[row,col]
            ax.bar(th, pct[m][k], width=np.deg2rad(20), color=color, alpha=.85)
            ax.set_theta_zero_location('N'); ax.set_theta_direction(-1)
            ax.set_ylim(0, rmax); ax.set_xticks(th[::2]); ax.set_xticklabels(LAB[::2], fontsize=7)
            ax.tick_params(axis='y', labelsize=6)
            ax.set_title(f'Month {m} {tag} (n={pct[m][2]})', fontsize=9)
    fig.suptitle(f'{name}: wind direction before / after shift by month (% of events, 16 points, from-direction)', y=.995)
    fig.tight_layout(); fig.savefig(f'{O}/windrose_{name}.png', dpi=90); plt.close(fig)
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
    # 月ごとの最頻方位(前→後)
    print(name); 
    for m in range(1,13):
        s=ev[ev.m==m]
        if len(s): print(f'  {m}月 n={len(s)} 最頻 前:{LAB[np.bincount(s.b,minlength=16).argmax()]} 後:{LAB[np.bincount(s.a,minlength=16).argmax()]}')
