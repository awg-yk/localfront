import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd, pickle
from kanto_common import load_stations
SPD=sys.argv[1]; R=pd.read_pickle(SPD+'/q/pts.pkl'); A=pickle.load(open(SPD+'/hourly.pkl','rb')); S=load_stations('../data/kanto_amedas_stations_alt200.csv')
C=pd.read_csv('../data/speed_cell_events.csv.gz')
box=lambda d,la,lo:d[(d[la]>=35.98)&(d[la]<=36.52)&(d[lo]<=139.52)]
def octant(ex,ey): return np.array(['E','NE','N','NW','W','SW','S','SE'])[np.round(np.degrees(np.arctan2(ey,ex))/45).astype(int)%8]
for nm,d in (('NW inland',box(C,'lat','lon')),('all',C)):
    q=d[d.v<=-2]; w=octant(-q.ux,-q.uy); print(nm,'ret cell-events',len(q),'events',q.event.nunique(),pd.Series(w).value_counts(normalize=True).round(2).to_dict(),'|v| med',q.v.abs().median())
C['o']=octant(-C.ux,-C.uy); b=box(C,'lat','lon'); b=b[b.v<=-2]
r=box(R,'la','lo'); print('points in NW',len(r),'on core(<=3km)',round((r.dc<=3).mean(),2),' all region core share',round((R.dc<=3).mean(),2), 'dist to core median',r.dc.median())
rr=r[r.v<=-2]; rr=rr.assign(o=octant(rr.nx,rr.ny)); print('ret points',len(rr),'core share',round((rr.dc<=3).mean(),2)); print(rr.groupby('o').agg(n=('v','size'),ev=('e','nunique'),core=('dc',lambda x:(x<=3).mean())).round(2))
N=['秩父','寄居','熊谷','上里見','前橋','伊勢崎','桐生','館林','佐野','小山','久喜','所沢','越谷','東京']; N=[n for n in N if n in A and n in S]
for nm,os in (('to NE/E/N',['NE','E','N']),('to SE/S',['SE','S'])):
    h=rr[rr.o.isin(os)].groupby('t').size(); h=h[h>=5].index
    T=pd.DataFrame({n:A[n].temp.reindex(h) for n in N}); an=T.sub(T.mean(axis=1),axis=0)
    U=pd.DataFrame({n:-A[n].ws.reindex(h)*np.sin(np.radians(A[n].wd.reindex(h))) for n in N}); V=pd.DataFrame({n:-A[n].ws.reindex(h)*np.cos(np.radians(A[n].wd.reindex(h))) for n in N})
    print(nm,'hours',len(h),'start-hour',pd.Series(h.hour//6*6).value_counts().sort_index().to_dict()); print(pd.DataFrame(dict(lat=[S[n][0] for n in N],lon=[S[n][1] for n in N],dT=an.mean().values,u=U.mean().values,v=V.mean().values),index=N).round(2).to_string())
# rows by west-east sub-box
q=b.copy(); q['west']=np.where(q.lon<=139.2,'w','e'); q['row']=(q.lat//.15*.15).round(2); print(q.groupby(['row','west']).o.value_counts().unstack(fill_value=0)); print(q.groupby(['lat','lon']).size().describe())
g=b.groupby(['lat','lon']).event.nunique(); print('events/cell median',g.median(), 'whole map', C[C.v<=-2].groupby(['lat','lon']).event.nunique().median())
rr=rr.assign(ne=rr.o.isin(['NE','E'])); x=rr[rr.ne].groupby('e').agg(n=('v','size'),h=('t','nunique'),v=('v','median')).sort_values('n',ascending=False).head(8); print(x)
sp=pd.read_csv('../data/speed_spans.csv').set_index('event'); print(sp.loc[x.index,'start'])
print('stations in area', [(n,round(S[n][0],2),round(S[n][1],2)) for n in S if S[n][0]>=35.95 and S[n][1]<=139.7])
