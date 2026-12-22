"""check_foothill_wind.py の続き。比べる相手を「熊谷の上空300〜1100 m が南風(v > 1 m/s)で、前線の事例でない時刻」に絞る(北西の季節風の日を除く)。時刻と季節は、寒気移流の時刻に合わせて重みをつける。
使い方(scripts から): PYTHONPATH=. python3 check_foothill_wind2.py <hourly.pkl> <標高タイル> <pts.pkl>"""
import sys, pickle, glob
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter
import kanto_grid as K
from kanto_common import load_stations
from kanto_dem import load_dem
D='../data'; ST=['寄居','鳩山','上里見','前橋','桐生','佐野']
def rd(f):
    w=pd.read_csv(f,usecols=['time','station','height_m','v']); w=w[(w.station=='kumagaya')&w.height_m.between(300,1100)]; h=pd.to_datetime(w.time).dt.round('h'); return w.v.groupby(h).mean()
if __name__=='__main__':
    HP,DEM,PT=sys.argv[1:4]; rng=np.random.default_rng(0)
    with Pool(4) as p: P=pd.concat(p.map(rd,sorted(glob.glob(f'{D}/windprofiler/wp_*.csv.gz')),chunksize=1)).groupby(level=0).mean()
    S=load_stations(f'{D}/kanto_amedas_stations_alt200.csv'); A=pickle.load(open(HP,'rb')); E,sea,px,py=load_dem('../viewer',DEM); mpp=K.KX/(px(141.)-px(140.)); G=gaussian_filter(np.nan_to_num(E),5/mpp)
    r=pd.read_pickle(PT); r=r[(r.la>=35.975)&(r.lo<=139.625)]; h=r.groupby('t').agg(n=('v','size'),v=('v','median'),e=('e','first')); h=h[h.n>=5]; q=h[h.v<=-2]; q=q[P.reindex(q.index).values>1]; st=h[h.v.abs()<2]; st=st[P.reindex(st.index).values>1]
    sp=pd.read_csv(f'{D}/speed_spans_all.csv',parse_dates=['start','end']); ev=pd.DatetimeIndex(np.concatenate([pd.date_range(a,b,freq='h').values for a,b in zip(sp.start,sp.end)]))
    c=P[(P>1)&P.index.month.isin([11,12,1,2,3])].index; c=c[(c>='2009-11-01')&~c.isin(ev)]; k=lambda i: i.month.values*10+i.hour.values//3; w=pd.Series(k(q.index)).value_counts()/pd.Series(k(c)).value_counts(); wt=w.reindex(k(c)).fillna(0).values
    print('寒気移流',len(q),'時刻',q.e.nunique(),'事例 停滞',len(st),st.e.nunique(),'比べる時刻',(wt>0).sum()); avg=lambda x:np.nansum(x*wt)/np.sum(wt*np.isfinite(x)); X,Y,Z={}, {}, {}; rows=[]
    day=c.normalize()
    for n in ST+['熊谷']:
        a=A[n]; a=a[~a.index.duplicated()]; o=np.radians(a.wd); u=(-a.ws*np.sin(o)).where(a.ws!=0,0); v=(-a.ws*np.cos(o)).where(a.ws!=0,0); rr,cc=int(py(S[n][0])),int(px(S[n][1])); d=np.array([-(G[rr,cc+3]-G[rr,cc-3]),-(G[rr-3,cc]-G[rr+3,cc])]); d/=np.hypot(*d); s=u*d[0]+v*d[1]; f=((a.ws>=.5)&(s>=.707*a.ws)).where(a.ws.notna()).astype(float); dT=a.temp.shift(-1,freq=None)-a.temp
        X[n],Y[n],Z[n]=s.reindex(q.index).values,s.reindex(c).values,s.reindex(st.index).values
        rows.append(dict(地点=n,寒気移流=np.nanmean(X[n]),停滞=np.nanmean(Z[n]),ふだん南風=avg(Y[n]),率_寒気移流=f.reindex(q.index).mean()*100,率_停滞=f.reindex(st.index).mean()*100,率_ふだん=avg(f.reindex(c).values)*100,dT_寒気移流=dT.reindex(q.index).mean(),dT_停滞=dT.reindex(st.index).mean(),dT_ふだん=avg(dT.reindex(c).values)))
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    mx,my=np.nanmean([X[n] for n in ST],0),np.nanmean([Y[n] for n in ST],0); g=[v.values for _,v in pd.Series(mx).groupby(q.e.values)]; b=[np.nanmean(np.concatenate([g[i] for i in rng.integers(0,len(g),len(g))])) for _ in range(1000)]
    print('6地点の下り成分 寒気移流 %.2f [%.2f, %.2f] 停滞 %.2f ふだん(上空南風) %.2f'%(np.nanmean(mx),*np.percentile(b,[2.5,97.5]),np.nanmean([np.nanmean(Z[n]) for n in ST]),avg(my)))
