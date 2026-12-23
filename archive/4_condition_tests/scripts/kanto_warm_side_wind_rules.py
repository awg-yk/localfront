"""線ごとに『暖気側の風が寒気側へ向かっていない線』などを外した場合の、事例数と判定済みの事例への影響"""
import sys; sys.path[:0]=['.','/tmp/claude-0/s/873428040939/scratchpad/min']
import numpy as np,pandas as pd
from kanto_profile_runs import flags
from kanto_profile_events import *
from kanto_profile_eval import events
SP='/tmp/claude-0/s/873428040939/scratchpad'; D='../data'; f=flags(D); W=pd.read_pickle(SP+'/min/warmwind.pkl'); m=missing(D); out=(f.index>=GAP[0])&(f.index<=GAP[1]); ok=shape_ok(f)
C=pd.read_pickle(SP+'/min/crit.pkl'); X=pd.read_csv(D+'/trial/event_exclusions.csv',parse_dates=['start','end']); Kp=X[X.excluded.isna()]; B=pd.read_csv(SP+'/min/excl_before.csv',parse_dates=['start','end']); ov=lambda q,a,b:(q.start<=b)&(q.end>=a)
AD=Kp[[not ov(B,a,b).any() for a,b in zip(Kp.start,Kp.end)]]; g=(f.dep>=600).astype(float).where(f.dep.notna())
hit=lambda E,q:int(sum(ov(E,a,b).any() for a,b in zip(q.start,q.end)))
G={'良47':C[C.g.isin(['局地(以前)','CADよい','局地(新)'])],'総26':C[C.g.str.startswith('総観')],'違14':C[C.g.isin(['違う(以前)','違う(新)'])],'日前11':C[C.g=='日:前線'],'日違7':C[C.g=='日:違う'],'CAD85':C[C.g=='CAD85'],'今216':Kp,'加34':AD}
def run(keep):
    r=W[keep]; E=events(ok.values&np.asarray(f.index.isin(r.t))&~out,f.index,6); ms=np.array([m[a:b].mean() for a,b in zip(E.start,E.end)]); E=E[~(ms>MISS_MAX)].reset_index(drop=True); q=r.sort_values('len').groupby('t')[['dv','de']].last().reindex(f.index)
    ty=np.array([0 if not g[a:b].mean()>=.5 else 1 if q.de[a:b].median()>q.dv[a:b].median() else 2 if f.turn[a:b].mean()<=-30 else 3 for a,b in zip(E.start,E.end)]); E=E[ty!=2].reset_index(drop=True); return E[sea_wind(f,E)>=.5].reset_index(drop=True)
EW=(W.ny.abs()>W.nx.abs()); TB=EW&W.lat.between(35.2,35.85)&(W.lon<140.3); no=W.wv<0
if __name__=='__main__':
    print('線',len(W),'東西向き',EW.sum(),'東京湾付近の東西向き',TB.sum(),'うち暖気側が北寄り(v<0)',(TB&no).sum(),'東西向き全体で',(EW&no).sum(),'南北向きで',(~EW&no).sum()); inn=lambda q:pd.concat([W[(W.t>=a)&(W.t<=b)].assign(ev=e) for e,a,b in zip(q.event,q.start,q.end)])
    for n,q in (('加34',AD),('今216',Kp)):
        z=inn(q); e=(z.ny.abs()>z.nx.abs()); t=e&z.lat.between(35.2,35.85)&(z.lon<140.3)&(z.wv<0); print(n,'線',len(z),'東京湾・東西・暖気側北寄り',t.sum(),'事例',z.ev[t].nunique(),z.ev[t].value_counts().head(14).to_dict(),' その toc',z.toc[t].describe().round(2).to_dict() if t.any() else '')
        k=~e&(z.lon>140.3); print('   鹿島灘の南北の線',k.sum(),'toc<0',(z.toc[k]<0).sum(),'toc<0.5',(z.toc[k]<.5).sum(),'toc 中央',round(z.toc[k].median(),2),'wv<0',(z.wv[k]<0).sum())
    O=[]
    for n,k in {'今':W.toc>-99,'toc>=-1':W.toc>=-1,'toc>=0':W.toc>=0,'toc>=0.5':W.toc>=.5,'toc>=1':W.toc>=1,'東西向きで v<0 を除く':~(EW&no),'東西向きで v<-1 を除く':~(EW&(W.wv<-1)),'東京湾の東西で v<0 を除く':~(TB&no),'向かう割合>=.5':W.tocf>=.5}.items():
        E=run(k); O.append(dict(条件=n,線=int(k.sum()),事例=len(E),**{a:hit(E,b) for a,b in G.items()}))
    pd.options.display.width=220; print(pd.DataFrame(O).to_string(index=False))
    for n,k in (('toc>=0',W.toc>=0),('東西v<0',~(EW&no))):
        E=run(k); print(n,'なくなる',[(r.event,r.label if isinstance(r.label,str) else '','CAD' if r.cad else '') for r in Kp.itertuples() if not ov(E,r.start,r.end).any()]); q=G['良47']; print('  落ちる良',[(r.g,r.id) for r in q.itertuples() if ov(run(W.toc>-99),r.start,r.end).any() and not ov(E,r.start,r.end).any()])
