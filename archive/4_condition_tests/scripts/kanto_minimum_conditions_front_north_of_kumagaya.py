"""線が熊谷の北側を通る時刻(熊谷の経度 ± 0.3° で、36.15°N より北に、南側が暖気の線がある)は、熊谷の地上の条件を問わない"""
import sys; sys.path[:0]=['.','/tmp/claude-0/s/873428040939/scratchpad/min']
from north import *
from multiprocessing import Pool
import kanto_grid as K
from kanto_common import load_stations
from kanto_profile_runs import threshold
from kanto_profile_events import is_boso
from scipy.interpolate import RegularGridInterpolator as RG
base_on=up&f.index.isin(RR.t)&~out; H=f.index[base_on&~KU]; SS=load_stations('../data/kanto_amedas_stations_alt200.csv'); NN=[n for n in SS if n in A]; xy=K.station_xy(SS,NN); mask=K.make_mask(xy); gg=lambda k_:np.array([A[n][k_][~A[n].index.duplicated()].reindex(H).values for n in NN]).T
Tm,ws,wd=gg('temp'),gg('ws'),np.radians(gg('wd')); Vs,Us=np.where(ws==0,0,-ws*np.cos(wd)),np.where(ws==0,0,-ws*np.sin(wd)); TH=threshold(D,20)
def one_(i):
    F=K.interp(xy,Tm[i],mask); G_,TF,nx,ny=K.gradients(F); V,U=K.interp(xy,Vs[i],mask),K.interp(xy,Us[i],mask); ni=RG((K.GY[:,0],K.GX[0]),np.nan_to_num(ny),bounds_error=False,fill_value=0)
    for r in K.front_runs(G_,TF,nx,ny,V,TH,50,U=U):
        if not K.wind_ok(r) or is_boso(r['xy']): continue
        p=r['xy']; lo,la=p[:,0]/K.KX+140,p[:,1]/K.KY+36
        if ((abs(lo-139.38)<=.3)&(la>36.15)&(ni(p[:,::-1])<0)).any(): return True
    return False
if __name__=='__main__':
    with Pool(4) as p: z=np.array(p.map(one_,range(len(H)),chunksize=8))
    NF=pd.Series(f.index.isin(H[z]),f.index); NF.to_pickle(SP+'/min/northflag.pkl'); print('熊谷の地上で落ちる時刻',len(H),'うち線が熊谷の北',int(z.sum()))
    Ea=run3(KU); E=run3(KU|NF); new=E[[not ov(Ea,a,b) for a,b in zip(E.start,E.end)]]; h=lambda E:int(((E.end-E.start)/pd.Timedelta('1h')+1).sum())
    for n_,e in (('今',Ea),('北を救う',E)): print(n_,len(e),'のべ',h(e),{a:hit(e,b) for a,b in G.items()})
    print('新しい',[(str(a)[:13],str(b)[:13],int(NF[a:b].sum())) for a,b in zip(new.start,new.end)]); print('違14',[(r.g,r.id) for r in G['違14'].itertuples() if hit(E,G['違14'].loc[[r.Index]])])
    ch=[(str(a)[:13],int((b-a)/pd.Timedelta('1h'))+1,[int((y-x)/pd.Timedelta('1h'))+1 for x,y in zip(Ea.start,Ea.end) if x<=b and y>=a]) for a,b in zip(E.start,E.end)]; ch=[c_ for c_ in ch if c_[2] and c_[1]>sum(c_[2])]; print('長くなった事例',len(ch),sorted(ch,key=lambda x:sum(x[2])-x[1])[:15]); print('消えた',[(str(a)[:13]) for a,b in zip(Ea.start,Ea.end) if not ov(E,a,b)])
