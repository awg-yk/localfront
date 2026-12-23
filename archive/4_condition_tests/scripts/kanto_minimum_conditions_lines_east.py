"""(追加: 銚子の東風成分 ≥ 3 で勝浦の上空 < -1 の時刻) ≥ -1、熊谷の地上 南 < 3・東 < 3 の時刻について、上位20・30・40%の線(30 km以上)を計算"""
import sys,pickle; sys.path.insert(0,'.')
from multiprocessing import Pool
import numpy as np,pandas as pd
import kanto_grid as K
from kanto_common import load_stations
from kanto_profile_runs import flags,threshold
from kanto_profile_events import is_boso
SP=sys.argv[1]; D='../data'; PCT=(20,30,40); f=flags(D); ge=lambda s,a:(s>=a)|s.isna()
A0=pickle.load(open(SP+'/hourly.pkl','rb'))['銚子']; A0=A0[~A0.index.duplicated()].reindex(f.index); e=np.where(A0.ws==0,0,A0.ws*np.sin(np.radians(A0.wd)))
H=f.index[(e>=3)&(f.katm<-1).values&ge(f.kum,-1).values&~(f.sfc>=3).values&~(f.sfcu<=-3).values]
A=pickle.load(open(SP+'/hourly.pkl','rb')); S=load_stations('../data/kanto_amedas_stations_alt200.csv'); N=[n for n in S if n in A]; xy=K.station_xy(S,N); mask=K.make_mask(xy)
q=lambda k:np.array([A[n][k][~A[n].index.duplicated()].reindex(H).values for n in N]).T
Tm,ws,wd=q('temp'),q('ws'),np.radians(q('wd')); Vs,Us=np.where(ws==0,0,-ws*np.cos(wd)),np.where(ws==0,0,-ws*np.sin(wd)); del A
THR=[threshold(D,p) for p in PCT]
def one_(i):
    F=K.interp(xy,Tm[i],mask); G,TF,nx,ny=K.gradients(F); V,U=K.interp(xy,Vs[i],mask),K.interp(xy,Us[i],mask)
    return [(H[i],p,r['len_km'],r['dv'],r['de'],r['lat'],r['lon'],is_boso(r['xy'])) for p,th in zip(PCT,THR) for r in K.front_runs(G,TF,nx,ny,V,th,30,U=U)]
if __name__=='__main__':
    print(len(H),'/',len(f),flush=True)
    with Pool(4) as p: R=pd.DataFrame([x for r in p.imap(one_,range(len(H)),chunksize=32) for x in r],columns=['t','pct','len','dv','de','lat','lon','boso'])
    R.to_pickle(SP+'/min/ext2.pkl'); print(len(R),R.groupby('pct').size().to_dict())
