import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd, pickle
from scipy.ndimage import distance_transform_edt as edt
from scipy.interpolate import RegularGridInterpolator
import kanto_grid as K
from kanto_common import load_stations
from kanto_dem import load_dem
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
SPD=sys.argv[1]; S=load_stations('../data/kanto_amedas_stations_alt200.csv'); A=pickle.load(open(SPD+'/hourly.pkl','rb')); names=[n for n in S if n in A]; xy=K.station_xy(S,names); mask=K.make_mask(xy)
E,sea,px,py=load_dem('../viewer',SPD+'/dem'); mpp=111.2*np.cos(np.radians(36))/(px(141.)-px(140.))
s=sea[::4,::4]; d=(edt(~s)-edt(s))*mpp*4
def dist(lon,lat):
    c=np.clip(px(np.asarray(lon))/4,0,d.shape[1]-1).astype(int); r=np.clip(py(np.asarray(lat))/4,0,d.shape[0]-1).astype(int); return d[r,c]
dn=np.array([dist(S[n][1],S[n][0]) for n in names])
for n in ('北茨城','日立','水戸','鉾田','鹿嶋','銚子','横芝光','土浦','笠間'): print(n,'coast km',round(float(dn[names.index(n)]),1))
rows=[]
for d0 in (0,3,6,10):
    for w in (4,8):
        T=9-4*np.tanh((dn-d0)/w); F=K.interp(xy,T,mask); G,TFP,nx,ny=K.gradients(F)
        r=K.front_runs(G,TFP,nx,ny,np.zeros_like(F),21.6,50)
        P=np.concatenate([q['xy'] for q in r]) if r else np.empty((0,2)); lo=P[:,0]/K.KX+140; la=P[:,1]/K.KY+36
        o=[]
        for a,b in ((35.9,36.05),(36.05,36.2),(36.2,36.35),(36.35,36.5),(36.5,36.7)):
            m=(la>=a)&(la<b)&(lo>140.3); o.append(round(float(np.median(dist(lo[m],la[m]))),1) if m.sum() else None)
        rows.append((d0,w,*o))
print('synthetic: true front d0 km inland; found line distance inland (neg=sea) by lat band'); print(pd.DataFrame(rows,columns=['d0','w','35.9','36.05','36.2','36.35','36.5']).to_string(index=False))
# observed hours with core line over the sea at 36.2-36.5
R=pd.read_pickle(SPD+'/q/pts.pkl'); R=R[(R.dc<=3)&(R.lo>140.3)&(R.la.between(36.1,36.5))]; R['d']=dist(R.lo.values,R.la.values)
print('core points 36.1-36.5: share over sea',round((R.d<0).mean(),2),'median d',round(R.d.median(),1)); off=R[R.d<-2]; h=off.groupby('t').size(); h=h[h>=5].index; print('hours',len(h),'events',off.e.nunique(),pd.Series(h.hour//6*6).value_counts().sort_index().to_dict())
N=['北茨城','日立','水戸','鉾田','鹿嶋','銚子','笠間','土浦','つくば（館野）']; N=[n for n in N if n in A]
T=pd.DataFrame({n:A[n].temp.reindex(h) for n in N}); ws=pd.DataFrame({n:A[n].ws.reindex(h) for n in N}); wd=pd.DataFrame({n:A[n].wd.reindex(h) for n in N})
print(pd.DataFrame(dict(T=T.mean(),u=(-ws*np.sin(np.radians(wd))).mean(),v=(-ws*np.cos(np.radians(wd))).mean())).round(1).to_string())
