"""条件の全体を南の型と東の型に分けた場合。
南の型: 風の差は南風成分 dv>=2、勝浦の上空の南風>=2、館山か勝浦が 3 m/s 以上で北寄りでない / 東の型: 風の差は東風成分 de>=2、銚子の東風成分>=3(勝浦の上空は問わない)。共通: 熊谷の地上と上空、温度傾度、長さ"""
import sys; sys.path[:0]=['.','/tmp/claude-0/s/873428040939/scratchpad/min']
import numpy as np,pandas as pd
from kanto_profile_runs import flags
from kanto_profile_events import *
from kanto_profile_eval import events
SP='/tmp/claude-0/s/873428040939/scratchpad'; D='../data'; f=flags(D); m=missing(D); out=(f.index>=GAP[0])&(f.index<=GAP[1]); ge=lambda s,a:(s>=a)|s.isna()
C=pd.read_pickle(SP+'/min/crit.pkl'); X=pd.read_csv(SP+'/min/excl_216.csv',parse_dates=['start','end']); Kp=X[X.excluded.isna()]; B=pd.read_csv(SP+'/min/excl_before.csv',parse_dates=['start','end']); ov=lambda q,a,b:(q.start<=b)&(q.end>=a)
AD=Kp[[not ov(B,a,b).any() for a,b in zip(Kp.start,Kp.end)]]; g=(f.dep>=600).astype(float).where(f.dep.notna()); hit=lambda E,q:int(sum(ov(E,a,b).any() for a,b in zip(q.start,q.end)))
G={'良47':C[C.g.isin(['局地(以前)','CADよい','局地(新)'])],'総26':C[C.g.str.startswith('総観')],'違14':C[C.g.isin(['違う(以前)','違う(新)'])],'日前11':C[C.g=='日:前線'],'日違7':C[C.g=='日:違う'],'CAD85':C[C.g=='CAD85'],'今216':Kp,'加34':AD}
kg=ge(f.kum,1)&~(f.sfc>=1)&~(f.sfcu<=-1); Q=pd.read_pickle(SP+'/min/trimc.pkl'); L={'切らない':Q[Q.h==-1],'切る':Q[Q.h==2]}
def fin(on,q,coast=None):
    E=events(on.values&~out,f.index,6); 
    if not len(E): return E.assign(ct=[])
    ms=np.array([m[a:b].mean() for a,b in zip(E.start,E.end)]); E=E[~(ms>MISS_MAX)].reset_index(drop=True); q=q.sort_values('len').groupby('t')[['dv','de']].last().reindex(f.index)
    ty=np.array([0 if not g[a:b].mean()>=.5 else 1 if q.de[a:b].median()>q.dv[a:b].median() else 2 if f.turn[a:b].mean()<=-30 else 3 for a,b in zip(E.start,E.end)]); E=E[ty!=2].reset_index(drop=True)
    return E if coast is None else E[np.array([coast[a:b].mean() for a,b in zip(E.start,E.end)])>=.5].reset_index(drop=True)
at=lambda q:pd.Series(f.index.isin(q.t),f.index)
def types(q,hourly):
    S=kg&at(q[q.dv>=2])&ge(f.katm,2); Ea=kg&at(q[q.de>=2])&(f.sea_e>=3); cs=f.sea_s
    if hourly: S=S&cs
    return S,Ea,cs
def union(a,b):
    q=sorted([(x,y,'南') for x,y in zip(a.start,a.end)]+[(x,y,'東') for x,y in zip(b.start,b.end)]); o=[]
    for x,y,t in q:
        if o and x<=o[-1][1]+pd.Timedelta('1h'): o[-1][1]=max(o[-1][1],y); o[-1][2]=o[-1][2]+(t if t not in o[-1][2] else '')
        else: o.append([x,y,t])
    return pd.DataFrame(o,columns=['start','end','ty'])
if __name__=='__main__':
    pd.options.display.width=250; O=[]; Es={}
    def add(n,E): Es[n]=E; O.append(dict(条件=n,事例=len(E),**{a:hit(E,b) for a,b in G.items()},型=E.ty.value_counts().to_dict() if 'ty' in E else ''))
    for k,q in L.items():
        add(f'今の条件・{k}',fin(kg&at(q)&(ge(f.katm,2)|(f.sea_e>=3)),q,f.sea_s|(f.sea_e>=3)))
        S,Ea,cs=types(q,False); a,b=fin(S,q[q.dv>=2],cs),fin(Ea,q[q.de>=2]); add(f'型ごとに6時間・{k}',union(a,b))
        S,Ea,cs=types(q,True); add(f'時刻ごとに型を判定・途中で型が変わるのは可・{k}',fin((S|Ea),q))
        S,Ea,cs=types(q,False); add(f'同(南の海岸の風は半分以上)・{k}',fin((S|Ea),q,cs|(f.sea_e>=3)))
    print(pd.DataFrame(O).to_string(index=False))
    b=Es['今の条件・切る']
    for n in ('型ごとに6時間・切らない','型ごとに6時間・切る','同(南の海岸の風は半分以上)・切る'):
        E=Es[n]; print(n,'\n 落ちる良',[(r.g,r.id,str(r.start)[:10]) for r in G['良47'].itertuples() if hit(b,G['良47'].loc[[r.Index]]) and not hit(E,G['良47'].loc[[r.Index]])]); print(' 今216でなくなる',[(int(r.event),r.label[:14] if isinstance(r.label,str) else '','CAD' if r.cad else '') for r in Kp.itertuples() if not ov(E,r.start,r.end).any()])
