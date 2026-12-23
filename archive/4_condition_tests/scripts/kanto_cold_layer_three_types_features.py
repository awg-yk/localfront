import pandas as pd,numpy as np,sys; sys.path.insert(0,'.')
from kanto_profile_runs import flags
D='../data'; X=pd.read_csv('/tmp/claude-0/s/873428040939/scratchpad/q/synfeat_turn.csv',index_col=0,parse_dates=['start','end']); X=X[[c for c in X if '層_' not in c and '気圧' not in c]].copy(); f=flags(D); P=pd.read_csv(f'{D}/profile_hourly.csv.gz',index_col=0,parse_dates=True)
R=pd.read_csv(f'{D}/profile_runs.csv.gz',parse_dates=['t']); R=R[R.pct==20]; R=R[(R.dv>=2)|(R.de>=2)]; g=R.sort_values('len_km').groupby('t').last() if 'len_km' in R else R.groupby('t').last()
def md(u,v): return np.degrees(np.arctan2(-u,-v))%360
Z=np.arange(300,3001,300); rows={}
for e,r in X.iterrows():
    s=slice(r.start,r.end); q=P[s]; o={}
    for h in (600,900,1200): o[f's{h}']=(f.dep[s]>=h).astype(float).where(f.dep[s].notna()).mean()
    o['dv'],o['de']=g[s].dv.median(),g[s].de.median(); u,v=q.sfc_u.mean(),q.sfc_v.mean(); o['sfc']=md(u,v)
    for n,a,b in (('low',300,900),('mid',1200,2100),('up',2100,3000)):
        z=[x for x in Z if a<=x<=b]; o[n]=md(np.nanmean(q[[f'kum_u{x}' for x in z]]),np.nanmean(q[[f'kum_v{x}' for x in z]]))
    o['kv1500_3000']=np.nanmean(q[[f'kum_v{x}' for x in range(1500,3001,300)]]); rows[e]=o
Y=X[['start','end','truth','src','cadx','now','nc','cu','near']].join(pd.DataFrame(rows).T); Y['turn']=X['熊谷 300〜3000']; Y.to_csv('/tmp/claude-0/s/873428040939/scratchpad/q/three.csv')
pd.options.display.width=260
print({h:{k:int(((Y[f's{h}']>=.5)&m).sum()) for k,m in {'全':Y.now|~Y.now,'今202':Y.now,'総観19':Y.truth=='総観','局地(CAD以外)21':(Y.truth=='局地')&~Y.cadx,'局地?':Y.truth=='局地?','CAD18':Y.cadx&Y.now}.items()} for h in (600,900,1200)})
t=Y[(Y.s900>=.5)].copy(); t['c']=np.where(t.cadx,'CAD',''); print(t.sort_values(['c','truth','turn'])[['start','truth','c','now','nc','dv','de','sfc','low','mid','up','turn','s900','s1200']].round(1).to_string())
