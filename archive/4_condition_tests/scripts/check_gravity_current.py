"""寒気移流が重力流(密度流)で説明できるかの目安。前線の線から5〜25 km の観測点を冷たい側・暖かい側に分け、
  風の「暖かい側へ向かう成分」uc(冷たい側)・uw(暖かい側)と気温差 dT を、線の動く速さ c(暖かい側へ、m/s)と比べる。重力流なら uc >= c が目安(Simpson 1997 など)。
  理論の速さ c0 = Fr*sqrt(g*dT/T*h)(Fr = 0.7〜1.4、h は冷気の厚さ。ここでは測れないので仮の値)。
使い方(scripts から): PYTHONPATH=. python3 check_gravity_current.py <hourly.pkl> <pts.pkl>"""
import sys, pickle
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
import kanto_grid as K
from kanto_common import load_stations
S=load_stations('../data/kanto_amedas_stations_alt200.csv'); A=pickle.load(open(sys.argv[1],'rb')); N=[n for n in S if n in A]; xy=K.station_xy(S,N); alt=np.array([S[n][2] for n in N]); rng=np.random.default_rng(0)
R=pd.read_pickle(sys.argv[2]); R['nw']=(R.la>=35.975)&(R.lo<=139.625); T0=pd.DatetimeIndex(sorted(R.t.unique())); g=lambda k:pd.DataFrame({n:A[n][k][~A[n].index.duplicated()].reindex(T0) for n in N})
T,ws,wd=g('temp'),g('ws'),np.radians(g('wd')); U=(-ws*np.sin(wd)).where(ws!=0,0); V=(-ws*np.cos(wd)).where(ws!=0,0); out=[]
for (t,nw),r in R.groupby(['t','nw']):
    if len(r)<5: continue
    P=np.c_[(r.lo-140)*K.KX,(r.la-36)*K.KY]; d,j=cKDTree(P).query(xy); n=np.c_[r.nx,r.ny][j]; s=((xy-P[j])*n).sum(1); near=(d<=25)&(np.abs(s)>=5); c,w=near&(s<0),near&(s>0)
    if c.sum()<2 or w.sum()<2: continue
    q=U.loc[t].values*n[:,0]+V.loc[t].values*n[:,1]; x=T.loc[t].values+.0065*alt      # 標高による気温の差は 0.65℃/100 m で直す
    out.append(dict(t=t,e=r.e.iloc[0],nw=nw,v=r.v.median(),uc=np.nanmean(q[c]),uw=np.nanmean(q[w]),dT=np.nanmean(x[w])-np.nanmean(x[c]),Tm=np.nanmean(x[near])))
D=pd.DataFrame(out); D['c']=-D.v/3.6; D['ty']=np.where(D.v<=-2,'ret',np.where(D.v>=2,'adv','stall'))
def ci(q,k): G=[v.values for _,v in q.groupby('e')[k]]; return np.percentile([np.mean(np.concatenate([G[i] for i in rng.integers(0,len(G),len(G))])) for _ in range(500)],[2.5,97.5]).round(2)
for nw in (True,False):
    print('北西の内陸' if nw else 'それ以外の関東')
    for ty in ('ret','stall','adv'):
        q=D[(D.nw==nw)&(D.ty==ty)].dropna(); print(f' {ty} 時刻{len(q)} 事例{q.e.nunique()} 線の速さc {q.c.mean():.2f} 冷側の風uc {q.uc.mean():.2f} {ci(q,"uc")} 暖側の風uw {q.uw.mean():.2f} 気温差 {q.dT.mean():.1f} | uc>=c の割合 {(q.uc>=q.c).mean()*100:.0f}% c>uc+uw/2.. cとucの相関 {q[["c","uc"]].corr(method="spearman").iloc[0,1]:.2f} cと√dT {q[["c","dT"]].corr(method="spearman").iloc[0,1]:.2f}')
q=D[D.nw&(D.ty=='ret')].dropna(); dT=q.dT.median(); print('理論の速さ Fr*sqrt(g dT/T h) [m/s], dT=%.1f'%dT,{h:[round(f*np.sqrt(9.8*dT/(q.Tm.median()+273)*h),1) for f in (.7,1.0)] for h in (30,50,100,200)})
