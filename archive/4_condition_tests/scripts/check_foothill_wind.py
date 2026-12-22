"""北西の内陸(36.0°N以北・139.6°E以西)で前線が暖かい側へ動く時刻(寒気移流)に、山すその観測点の風が山から吹き下ろしているかを調べる。
下りの向き = 標高を5 km(ガウシアン)でならした面の傾き。ふだん = 同じ地点・同じ時刻・前後15日の、前線の事例でない時刻(同じ16冬)。範囲は事例を選び直した95%。
使い方(scripts から): PYTHONPATH=. python3 check_foothill_wind.py <hourly.pkl> <標高タイル> <pts.pkl(check_arrows_offshore_q2.py の出力)>"""
import sys, pickle, glob
import numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter
import kanto_grid as K
from kanto_common import load_stations
from kanto_dem import load_dem
HP,DEM,PT=sys.argv[1:4]; rng=np.random.default_rng(0); D='../data'
S=load_stations(f'{D}/kanto_amedas_stations_alt200.csv'); A=pickle.load(open(HP,'rb')); E,sea,px,py=load_dem('../viewer',DEM); mpp=K.KX/(px(141.)-px(140.)); G=gaussian_filter(np.nan_to_num(E),5/mpp)
def down(n):
    r,c=int(py(S[n][0])),int(px(S[n][1])); x,y=-(G[r,c+3]-G[r,c-3]),-(G[r-3,c]-G[r+3,c]); return np.array([x,y])/np.hypot(x,y)
ST=['寄居','鳩山','上里見','前橋','桐生','佐野']; VAL=['秩父','神流','西野牧']; FLAT=['熊谷','館林']
def uv(n):
    a=A[n]; a=a[(a.index>='2009-11-01')&(a.index.month.isin([11,12,1,2,3]))]; a=a[~a.index.duplicated()]; w=np.radians(a.wd); u,v=-a.ws*np.sin(w),-a.ws*np.cos(w); u[a.ws==0]=0; v[a.ws==0]=0; return pd.DataFrame(dict(u=u,v=v,ws=a.ws,T=a.temp))
W={n:uv(n) for n in ST+VAL+FLAT}
R=pd.read_pickle(PT); r=R[(R.la>=35.975)&(R.lo<=139.625)]; h=r.groupby('t').agg(n=('v','size'),v=('v','median'),e=('e','first'),la=('la','median'),nx=('nx','mean'),ny=('ny','mean')); h=h[h.n>=5]; h['ty']=np.where(h.v<=-2,'ret',np.where(h.v>=2,'adv','stall'))
sp=pd.read_csv(f'{D}/speed_spans_all.csv',parse_dates=['start','end']); ev=pd.DatetimeIndex(np.concatenate([pd.date_range(a,b,freq='h').values for a,b in zip(sp.start,sp.end)]))
def base(w,t):          # ふだん: 時刻ごとに同じ時・前後15日の平均量
    q=w[~w.index.isin(ev)]; out=[]
    for x in t:
        d=np.abs((q.index.dayofyear.values-x.dayofyear+182)%365-182); out.append(q[(q.index.hour==x.hour)&(d<=15)])
    return out
def ci(x,e):
    g=[v.values for _,v in x.groupby(e)]; b=[np.nanmean(np.concatenate([g[i] for i in rng.integers(0,len(g),len(g))])) for _ in range(800)]; return np.percentile(b,[2.5,97.5])
print('時刻数',h.ty.value_counts().to_dict(),'事例数',h.groupby('ty').e.nunique().to_dict()); rows=[]
for n in ST:
    d=down(n); w=W[n]; w['s']=w.u*d[0]+w.v*d[1]; w['f']=np.where(w.ws.isna(),np.nan,((w.ws>=.5)&(w.s>=.707*w.ws)).astype(float))
    for ty in ('ret','stall','adv'):
        q=h[h.ty==ty]; x=w.reindex(q.index); l,u=ci(x.s,q.e); rec=dict(地点=n,下り=round(np.degrees(np.arctan2(*d))%360),型=ty,下り成分=x.s.mean(),下限=l,上限=u,吹き下ろし率=x.f.mean()*100,風速=x.ws.mean())
        if ty=='ret': b=pd.concat(base(w,q.index)); rec.update(ふだん成分=b.s.mean(),ふだん率=b.f.mean()*100,ふだん風速=b.ws.mean())
        rows.append(rec)
print(pd.DataFrame(rows).round(2).to_string(index=False))
q=h[h.ty=='ret']; m=pd.concat([W[n].s.reindex(q.index) for n in ST],axis=1).mean(axis=1); b=np.mean([pd.concat(base(W[n],q.index)).s.mean() for n in ST]); print('6地点平均 下り成分 寒気移流',round(m.mean(),2),ci(m,q.e).round(2),'ふだん',round(b,2)); 
print('谷・平野の地点(寒気移流の平均風、ふだん)'); 
for n in VAL+FLAT:
    x=W[n].reindex(q.index); b=pd.concat(base(W[n],q.index)); az=lambda a:(np.degrees(np.arctan2(-a.u.mean(),-a.v.mean()))%360); print(n,'u %.2f v %.2f 風速 %.2f 風上の向き %.0f°'%(x.u.mean(),x.v.mean(),x.ws.mean(),az(x)),'| ふだん u %.2f v %.2f 風速 %.2f %.0f°'%(b.u.mean(),b.v.mean(),b.ws.mean(),az(b)))
print('線の場所と山すその風: 矢印が東〜北東(西の山すそ) / 南〜南西(北の山すそ)'); az=np.degrees(np.arctan2(q.nx,q.ny))%360
for nm,f,sts in (('西',(az>=20)&(az<=110),['寄居','鳩山']),('北',(az>=155)&(az<=245),['前橋','桐生','佐野'])):
    k=q[f]; print(nm,len(k),'時刻',k.e.nunique(),'事例',{n:(round(W[n].s.reindex(k.index).mean(),2),f"{W[n].f.reindex(k.index).mean()*100:.0f}%") for n in sts})
dT=pd.DataFrame({n:W[n]['T'].reindex(q.index+pd.Timedelta('1h')).values-W[n]['T'].reindex(q.index).values for n in ST+FLAT}).mean(); print('1時間の気温変化',dT.round(2).to_dict())
P=[]
for y in sorted(set(q.index.year)):
    for f in glob.glob(f'{D}/windprofiler/wp_{y}.csv.gz'):
        w=pd.read_csv(f,parse_dates=['time'],usecols=['time','station','height_m','u','v']); w=w[(w.station=='kumagaya')&w.height_m.between(300,1100)]; P.append(w.assign(h=w.time.dt.round('h')).groupby('h')[['u','v']].mean())
P=pd.concat(P); P=P.groupby(level=0).mean().reindex(q.index); ok=P.v.notna(); print('熊谷の上空300〜1100 m: 観測',ok.sum(),'/',len(q),'平均 u %.1f v %.1f'%(P.u.mean(),P.v.mean()),'南風成分>1:',round((P.v[ok]>1).mean()*100),'% 北風成分>1:',round((P.v[ok]<-1).mean()*100),'%')
for nm,f in (('上空が南風',P.v>1),('上空が北風',P.v<-1)): print(nm,f.sum(),'時刻',q.e[f].nunique(),'事例','6地点の下り成分',round(m[f].mean(),2),{n:round(W[n].s.reindex(q.index)[f].mean(),2) for n in ST})
