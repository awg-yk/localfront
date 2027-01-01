"""単純な条件(組の数・続く時間)の値を変えたときの数と、論文・確認済みの拾い方(kanto_simple_rule_test.py の続き)。使い方: python3 kanto_simple_rule_check.py <作業フォルダ(hourly.pkl、ren/bakL/data、w50/C.pkl)>"""
import sys; sys.path.insert(0,'.'); S=sys.argv[1].rstrip('/')+'/'
sys.argv=['x',S+'hourly.pkl','../data/kanto_amedas_stations_alt200.csv','../data',S+'ren/bakL/data','','','片境1:数3']
import kanto_simple_rule_test as X; G=X.G
import pickle,numpy as np,pandas as pd,kanto_profile_runs as PR,kanto_profile_events as PE,kanto_grid as K
from kanto_profile_eval import hit,events
P=pickle.load(open(G.HP,'rb')); St=G.load_stations(G.SPT); ALL=[n for n in St if n in P]; P={n:P[n][~P[n].index.duplicated()] for n in ALL}; f=PR.flags(G.D); w=f.sea_cho|f.sea_tat; I=f.index
net=lambda N,h:G.Net(*[np.array([P[n][k].reindex(h).values for n in N],float).T for k in ('temp','ws','wd')],np.asarray(K.station_xy(St,N),float))
cnt=lambda Z,a,n:np.array([(Z.v[i]&Z.masks(i,a)[0]).sum() for i in range(n)])
PC=pd.read_csv(G.D+'/paper_cases.csv'); ts=lambda s:pd.Timestamp(s.replace('時',':00')); PC['a']=[ts(p.split('〜')[0]) for p in PC.期間]; PC['b']=[ts(f"{p[:4]}-{p.split('〜')[1]}") for p in PC.期間]
uv=lambda x:((-x.ws*np.sin(np.radians(x.wd))).where(x.ws!=0,0),(-x.ws*np.cos(np.radians(x.wd))).where(x.ws!=0,0)); PP=[]
for r in PC.itertuples():
    h=pd.date_range(r.a-pd.Timedelta('36h'),r.b+pd.Timedelta('36h'),freq='h'); N=[n for n in ALL if P[n][['temp','ws']].reindex(h).notna().all(axis=1).mean()>.5]; Y=pd.DataFrame({f'{k}_{q}':v for k,s in (('cho','銚子'),('tat','館山')) for y in [P[s].reindex(h)] for q,v in zip(('ws','u','v'),(y.ws,*(z.round(2) for z in uv(y))))}); sea=(PR.sea_wind(Y,'cho')|PR.sea_wind(Y,'tat')).values.astype(bool); PP.append((r,h,sea,{a:cnt(net(N,h),a,len(h)) for a in ('片境1','片側')}))
W=net(ALL,I); syn=lambda a,b:(f.dep[a:b].dropna()>=PE.COLD_H).mean()>=PE.COLD_SHARE and f.turn[a:b].mean()<=-PE.TURN
X0=pd.read_csv(G.D0+'/event_exclusions.csv',parse_dates=['start','end']); J0=X0[X0.excluded.isna()]; C=J0[J0.label.notna()]; X1=pd.read_csv(G.D+'/event_exclusions.csv',parse_dates=['start','end']); J1=X1[X1.excluded.isna()]; CP=pickle.load(open(S+'w50/C.pkl','rb')); ln=np.array([max((z['len'] for z in q),default=0) for q in CP])
ov=lambda E,q:bool(((E.start<=q.end)&(E.end>=q.start)).any())
for a in ('片境1','片側'):
    c=cnt(W,a,len(I)); pickle.dump(c,open(S+f'gap/cnt_{a}.pkl','wb'))
    for n in (2,3,4):
        for d in (4,5,6,7,8):
            on=w.values&(c>=n); E=events(on,I,d); sy=np.array([syn(x,y) for x,y in zip(E.start,E.end)]); F=E[~sy]; pa=[(r.種類!='局地前線なし',ov(events(s&(q[a]>=n),h,d),type('o',(),dict(start=r.a,end=r.b)))) for r,h,s,q in PP]
            print(a,n,'組',d,'h 満たす',len(E),'総観除く',len(F),'論文',sum(y for x,y in pa if x),'前線なし',sum(y for x,y in pa if not x),'確認57',hit(F,C),'今167',hit(F,J1),end='')
            if n==3 and d==6:
                L=np.concatenate([ln[(I>=x)&(I<=y)&on] for x,y in zip(F.start,F.end)]); H=(F.end-F.start)/pd.Timedelta('1h')+1; print('\n  線の長さ≥50kmの時刻',(L>=50).mean().round(3),'線なし',(L==0).mean().round(3),'長さ中央',H.median(),H.max(),'\n  57で入らない',[(q.event,str(q.start)[:10],q.label[:8]) for q in C.itertuples() if not ov(F,q)],'\n  今の確認済みで外れる',[q.event for q in J1[J1.label.notna()].itertuples() if not ov(F,q)])
            else: print()
for r,h,s,q in PP:
    z=s&(q['片境1']>=3); e=events(z,h,3); print(r.論文[:12],r.a.date(),'最長の続き(h)',max([(y-x)/pd.Timedelta('1h')+1 for x,y in zip(e.start,e.end) if x<=r.b and y>=r.a],default=0),'組の最大',q['片境1'][(h>=r.a)&(h<=r.b)].max())
