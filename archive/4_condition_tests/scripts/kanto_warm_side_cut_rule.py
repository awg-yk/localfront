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
def smooth(p,x,h):
    if h==0: return x
    d=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))]; w=abs(d[:,None]-d[None])<=h; y=np.nan_to_num(x); ok=np.isfinite(x); y=np.where(ok if x.ndim==1 else ok.all(1)[:,None],y,0); c=w@(ok if x.ndim==1 else ok.all(1)).astype(float); c=np.where(c>0,c,np.nan); return (w@y)/(c if x.ndim==1 else c[:,None])
def one(i):
    F=K.interp(xy,T[i],mask); G,TF,nx,ny=K.gradients(F); V,U=K.interp(xy,Vs[i],mask),K.interp(xy,Us[i],mask); I=lambda Z:RG((K.GY[:,0],K.GX[0]),Z,bounds_error=False,fill_value=np.nan); vi,ui,xi,yi=I(V),I(U),I(np.nan_to_num(nx)),I(np.nan_to_num(ny)); o=[]
    for r in K.front_runs(G,TF,nx,ny,V,THR,50,U=U):
        p=r['xy']; n=np.c_[xi(p[:,::-1]),yi(p[:,::-1])]; wq,cq=(p+15*n)[:,::-1],(p-15*n)[:,::-1]; vw,vc,uw,uc=vi(wq),vi(cq),ui(wq),ui(cq)
        for h in (None,1,2,3):
            bad=np.zeros(len(p),bool)
            if h is not None:
                nn=smooth(p,n,10); sv,su=smooth(p,vw,10),smooth(p,uw,10); ew=abs(nn[:,1])>=abs(nn[:,0]); tc=-(su*nn[:,0]+sv*nn[:,1])<0; bb=(sv<0)&(ew if h==1 else tc if h==2 else ew|tc); sg=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))]; e=np.flatnonzero(np.diff(np.r_[0,bb.astype(int),0]))
                for x,y in zip(e[::2],e[1::2]):
                    if sg[y-1]-sg[x]>=30 or (sg[y-1]-sg[x])>=.999*sg[-1]: bad[x:y]=True
            j=0
            while j<len(p):
                if bad[j]: j+=1; continue
                k=j
                while k+1<len(p) and not bad[k+1]: k+=1
                q=p[j:k+1]; L=np.hypot(*np.diff(q,axis=0).T).sum() if len(q)>1 else 0
                if L>=50:
                    dv,de=np.nanmean(vw[j:k+1]-vc[j:k+1]),np.nanmean(uc[j:k+1]-uw[j:k+1])
                    if (dv>=2 or de>=2) and not is_boso(q): o.append((-1 if h is None else h,H[i],L,dv,de,q[:,1].mean()/K.KY+36,q[:,0].mean()/K.KX+140))
                j=k+1
    return o
if __name__=='__main__':
    with Pool(4) as p: L=[x for r in p.imap(one,range(len(H)),chunksize=16) for x in r]
    d=pd.DataFrame(L,columns='h t len dv de lat lon'.split()); d.to_pickle(SP+'/min/trimc.pkl'); print(d.groupby('h').len.agg(['size','sum','median']))
