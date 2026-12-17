"""候補の前線ライン(温度傾度の上位5%・50 km以上)の向きと、風の条件(南風成分の差・前線に直角な収束・風の差の大きさ)を比べる(2019/20〜2023/24冬の11〜3月)。"""
import sys, pickle, numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.interpolate import RegularGridInterpolator
sys.path.insert(0, '/home/user/localfront/2_kanto_front/scripts')
import kanto_grid as K
from kanto_common import load_stations
D='/home/user/localfront/2_kanto_front/data'
def init():
    global A,names,xy,mask,THR
    A=pickle.load(open(sys.argv[1],'rb')); S=load_stations(f'{D}/kanto_amedas_stations_alt200.csv')
    names=[n for n in S if n in A]; xy=K.station_xy(S,names); mask=K.make_mask(xy)
    THR=float(np.load(f'{D}/nm_runs.npz')['thrs'][1])
def one(t):
    T=np.array([A[n].temp.get(t,np.nan) for n in names]); ws=np.array([A[n].ws.get(t,np.nan) for n in names]); wd=np.array([A[n].wd.get(t,np.nan) for n in names])
    if np.isfinite(T).sum()<30: return []
    u=-ws*np.sin(np.radians(wd)); v=-ws*np.cos(np.radians(wd)); u[ws==0]=0; v[ws==0]=0
    F=K.interp(xy,T,mask); G,TFP,nx,ny=K.gradients(F); U=K.interp(xy,u,mask); V=K.interp(xy,v,mask)
    runs=K.front_runs(G,TFP,nx,ny,V,THR,50)
    ax=(K.GY[:,0],K.GX[0]); I=lambda a: RegularGridInterpolator(ax,a,bounds_error=False,fill_value=np.nan)
    UI,VI,NX,NY=I(U),I(V),I(np.nan_to_num(nx)),I(np.nan_to_num(ny))
    out=[]
    for r in runs:
        p=r['xy']; n=np.c_[NX(p[:,::-1]),NY(p[:,::-1])]; w=p+15*n; c=p-15*n
        du=UI(w[:,::-1])-UI(c[:,::-1]); dv=VI(w[:,::-1])-VI(c[:,::-1])
        nm=np.nanmean(n,0); nm/=np.hypot(*nm); tg=np.array([-nm[1],nm[0]])
        dvec=np.array([np.nanmean(du),np.nanmean(dv)])
        out.append(dict(t=t,len=r['len_km'],G=r['G_mean'],nx=nm[0],ny=nm[1],dvs=r['dv'],conv=-(dvec@nm),shear=abs(dvec@tg),dmag=np.hypot(*dvec)))
    return out
if __name__=='__main__':
    hrs=[t for t in pd.date_range('2019-11-01 01:00','2024-04-01 00:00',freq='h') if t.month in (11,12,1,2,3)]
    with Pool(4,initializer=init) as p: R=[x for o in p.map(one,hrs,chunksize=50) for x in o]
    R=pd.DataFrame(R); R.to_csv(f'{D}/orientation_check.csv',index=False); print(len(R))
