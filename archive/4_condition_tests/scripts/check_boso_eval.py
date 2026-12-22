import sys; sys.path.insert(0,'.')
import pandas as pd,numpy as np
from kanto_profile_eval import truth,hit,events
from kanto_profile_runs import flags
D='../data'; Q='/tmp/claude-0/s/873428040939/scratchpad/q/'; R=pd.read_pickle(Q+'boso_all.pkl'); M=pd.read_pickle(Q+'M.pkl')['平均']; f=flags(D); T=truth(D); X=pd.read_csv(D+'/event_exclusions.csv',parse_dates=['start','end']); o=[]; S={}
def dist(a,b): return np.hypot((a[1]-b[1])*90,(a[0]-b[0])*111)
def score(r,E):  # 飛び飛びの度合い: 2本以上の割合、次の時刻に40 km以上移る割合、線なしの割合 の平均
    L=r.sort_values('len',ascending=False).groupby('t')[['lat','lon']].first(); n=r.groupby('t').size(); z=[]
    for a,b in zip(E.start,E.end):
        h=pd.date_range(a,b,freq='h'); c=n.reindex(h).fillna(0); p=L.reindex(h).dropna().values; z.append(((c>=2).mean(),np.mean([dist(p[i],p[i+1])>=40 for i in range(len(p)-1)]) if len(p)>1 else np.nan,(c==0).mean()))
    return pd.DataFrame(z,columns=['2本以上','飛ぶ','線なし'])
V={'そのまま':R[R.v==0],'坂畑を外す':R[R.v==1],'坂畑・牛久を外す':R[R.v==2],'房総だけの線を使わない':R[(R.v==0)&(R.boso<=.5)]}
for nm,r in V.items():
    for th in (1,.4):
        E=events(np.asarray(f.index.isin(r.t)),f.index,6); E=E[[not M[a:b].mean()>th for a,b in zip(E.start,E.end)]].reset_index(drop=True); E['new']=[not ((X.start<=b)&(X.end>=a)).any() for a,b in zip(E.start,E.end)]; s=score(r,E).mean(); S[nm,th]=E
        o.append(dict(条件=nm+(' +抜け<=40%' if th<1 else ''),事例=len(E),新しい=int(E.new.sum()),**{k:hit(E,v) for k,v in T.items()},**(s*100).round(0).to_dict(),飛び飛び=round(s.mean()*100,1)))
pd.set_option('display.width',300); pd.set_option('display.unicode.east_asian_width',True); print(pd.DataFrame(o).to_string(index=False)); pd.to_pickle(S,Q+'BS.pkl')
