"""試し(2026-12-22): 坂畑・牛久を外した線を全時刻で引き直す。使い方: python3 check_boso_all.py <hourly.pkl> <出力.pkl>。比べは check_boso_eval.py"""
# 新しい案の時刻すべてで、坂畑(と牛久)を外した線を引き直す(上位20%だけ)
import sys; sys.path.insert(0,'.')
import pickle,numpy as np,pandas as pd
from multiprocessing import Pool
import kanto_grid as K
from kanto_common import load_stations
from kanto_profile_runs import flags
f=flags('../data'); ge=lambda s,a:(s>=a)|s.isna(); H=f.index[ge(f.kat,3)&ge(f.kum,1)&~(f.sfc>=1)&~((f.index>='2014-01-10 10:00')&(f.index<='2014-03-27 16:00'))]
A=pickle.load(open(sys.argv[1],'rb')); S=load_stations('../data/kanto_amedas_stations_alt200.csv'); N=[n for n in S if n in A]; XY=K.station_xy(S,N); MASK=K.make_mask(XY)
g=lambda k:np.array([A[n][k][~A[n].index.duplicated()].reindex(H).values for n in N]).T
T,ws,wd=g('temp'),g('ws'),np.radians(g('wd')); V=np.where(ws==0,0,-ws*np.cos(wd)); U=np.where(ws==0,0,-ws*np.sin(wd)); del A
OUT={0:[],1:['坂畑'],2:['坂畑','牛久']}; KP={v:np.array([n not in o for n in N]) for v,o in OUT.items()}
def one(i):
    o=[]
    for v,k in KP.items():
        F=K.interp(XY[k],T[i][k],MASK); G,TFP,nx,ny=K.gradients(F); Vg=K.interp(XY[k],V[i][k],MASK); Ug=K.interp(XY[k],U[i][k],MASK)
        for r in K.front_runs(G,TFP,nx,ny,Vg,13.0,50,U=Ug):
            if K.wind_ok(r): la=r['xy'][:,1]/K.KY+36; lo=r['xy'][:,0]/K.KX+140; o.append((H[i],v,r['len_km'],r['G_mean'],la.mean(),lo.mean(),((la<35.55)&(lo>139.8)).mean()))
    return o
if __name__=='__main__':
    print(len(H),flush=True)
    with Pool(4) as p: R=pd.DataFrame([x for r in p.imap_unordered(one,range(len(H)),chunksize=32) for x in r],columns=['t','v','len','G','lat','lon','boso'])
    R.to_pickle(sys.argv[2]); print('done',len(R))
