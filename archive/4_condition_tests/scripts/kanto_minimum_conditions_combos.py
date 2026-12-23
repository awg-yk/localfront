"""最低条件の試し(2026-12-23)。kanto_minimum_conditions_{limits,lines,combos,sample}.py の順に使う(もとの名前は crit・ext・combo・pick)。"""
import sys; sys.path.insert(0,'.')
import numpy as np,pandas as pd
from kanto_profile_runs import flags
from kanto_profile_eval import events,hit
from kanto_profile_events import missing,GAP
SP='/tmp/claude-0/s/873428040939/scratchpad'; D='../data'; f=flags(D); m=missing(D); R=pd.read_pickle(SP+'/min/ext.pkl'); R=R[~R.boso]; C=pd.read_pickle(SP+'/min/crit.pkl')
X=pd.read_csv(D+'/trial/event_exclusions.csv',parse_dates=['start','end']); K_=X[X.excluded.isna()]; out=(f.index>=GAP[0])&(f.index<=GAP[1]); ge=lambda s,a:(s>=a)|s.isna()
G={'良47':C[C.g.isin(['局地(以前)','CADよい','局地(新)'])],'総26':C[C.g.str.startswith('総観')],'違14':C[C.g.isin(['違う(以前)','違う(新)'])],'日前線11':C[C.g=='日:前線'],'日違7':C[C.g=='日:違う'],'CAD85':C[C.g=='CAD85'],'今191':K_}
g=(f.dep>=600).astype(float).where(f.dep.notna())
def run(pct,L,w,kat,kum,s,e,dur=6,miss=.4,turn=30):
    r=R[(R.pct==pct)&(R.len>=L)&((R.dv>=w)|(R.de>=w))]; E=events((ge(f.katm,kat)&ge(f.kum,kum)&~(f.sfc>=s)&~(f.sfcu<=-e)).values&np.asarray(f.index.isin(r.t))&~out,f.index,dur)
    ms=np.array([m[a:b].mean() for a,b in zip(E.start,E.end)]); E=E[~(ms>miss)].reset_index(drop=True); q=r.sort_values('len').groupby('t')[['dv','de']].last().reindex(f.index); t=[]
    for a,b in zip(E.start,E.end): t.append(0 if not g[a:b].mean()>=.5 else 1 if q.de[a:b].median()>q.dv[a:b].median() else 2 if f.turn[a:b].mean()<=-turn else 3)
    E['ct']=t; return E[E.ct!=2].reset_index(drop=True)
if __name__=='__main__':
    base=dict(pct=20,L=50,w=2,kat=2,kum=1,s=1,e=1); loose=dict(pct=30,L=30,w=1,kat=0,kum=0,s=2,e=2); O=[]
    def add(n,p):
        E=run(**p); E.to_pickle(f'{SP}/min/E_{n}.pkl'); O.append(dict(条件=n,事例=len(E),時間中央=((E.end-E.start)/pd.Timedelta('1h')+1).median(),**{k:hit(E,v) for k,v in G.items()},新=sum(not((K_.start<=b)&(K_.end>=a)).any() for a,b in zip(E.start,E.end))))
    add('今',base)
    for k in loose: add(f'{k}だけ緩める→{loose[k]}',{**base,k:loose[k]})
    add('風の形だけ緩める',{**base,**{k:loose[k] for k in('kat','kum','s','e')}}); add('地上だけ緩める',{**base,**{k:loose[k] for k in('pct','L','w')}})
    add('全部緩める20%',{**loose,'pct':20}); add('全部緩める30%',loose); add('全部緩める40%',{**loose,'pct':40})
    add('中間(20%50km1)',{**loose,'pct':20,'L':50}); add('中間(30%50km1)',{**loose,'L':50}); add('中間(20%50km1.5)',{**loose,'pct':20,'L':50,'w':1.5}); add('中間(30%50km1.5)',{**loose,'L':50,'w':1.5})
    pd.options.display.width=250; print(pd.DataFrame(O).to_string(index=False))
