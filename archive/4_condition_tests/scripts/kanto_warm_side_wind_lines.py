"""採用した条件の線ごとに、暖気側(線から15 km)の風と、その「寒気側へ向かう成分」toc = -(V暖・n)(n = 暖かい側を向く単位ベクトル)を計算する"""
import sys,pickle; sys.path.insert(0,'.')
from multiprocessing import Pool
import numpy as np,pandas as pd,kanto_grid as K
from scipy.interpolate import RegularGridInterpolator as RG
from kanto_common import load_stations
from kanto_profile_runs import flags,threshold
from kanto_profile_events import shape_ok,GAP
from kanto_boso_old import is_boso
SP='/tmp/claude-0/s/873428040939/scratchpad'; D='../data'; f=flags(D); R=pd.read_csv(D+'/profile_runs.csv.gz',parse_dates=['t']); R=R[(R.pct==20)&(R.len>=50)&((R.dv>=2)|(R.de>=2))]
H=f.index[shape_ok(f)&f.index.isin(R.t)&~((f.index>=GAP[0])&(f.index<=GAP[1]))]; print('時刻',len(H),flush=True)
A=pickle.load(open(SP+'/hourly.pkl','rb')); S=load_stations('../data/kanto_amedas_stations_alt200.csv'); N=[n for n in S if n in A]; xy=K.station_xy(S,N); mask=K.make_mask(xy); g=lambda k:np.array([A[n][k][~A[n].index.duplicated()].reindex(H).values for n in N]).T
T,ws,wd=g('temp'),g('ws'),np.radians(g('wd')); Vs,Us=np.where(ws==0,0,-ws*np.cos(wd)),np.where(ws==0,0,-ws*np.sin(wd)); del A; THR=threshold(D)
def one(i):
    F=K.interp(xy,T[i],mask); G,TF,nx,ny=K.gradients(F); V,U=K.interp(xy,Vs[i],mask),K.interp(xy,Us[i],mask); I=lambda Z:RG((K.GY[:,0],K.GX[0]),Z,bounds_error=False,fill_value=np.nan); vi,ui,xi,yi=I(V),I(U),I(np.nan_to_num(nx)),I(np.nan_to_num(ny)); o=[]
    for r in K.front_runs(G,TF,nx,ny,V,THR,50,U=U):
        if not K.wind_ok(r) or is_boso(r['xy']): continue
        p=r['xy']; n=np.c_[xi(p[:,::-1]),yi(p[:,::-1])]; q=(p+15*n)[:,::-1]; w=np.c_[ui(q),vi(q)]; toc=-(w*n).sum(1)
        q=(p-15*n)[:,::-1]; c=np.c_[ui(q),vi(q)]; tow=(c*n).sum(1)
        o.append((H[i],r['len_km'],r['dv'],r['de'],np.nanmean(toc),np.nanmean(toc>0),np.nanmean(tow),*np.nanmean(w,0),*np.nanmean(c,0),*n.mean(0),r['lat'],r['lon'],p[:,0].min()/K.KX+140,p[:,0].max()/K.KX+140,np.isfinite(toc).mean()))
    return o
if __name__=='__main__':
    with Pool(4) as p: L=[x for r in p.imap(one,range(len(H)),chunksize=16) for x in r]
    d=pd.DataFrame(L,columns='t len dv de toc tocf tow wu wv cu cv nx ny lat lon lo0 lo1 ok'.split()); d.to_pickle(SP+'/min/warmwind.pkl'); print(len(d)); print(d[['toc','tocf','wv','wu','ok']].describe().round(2))
