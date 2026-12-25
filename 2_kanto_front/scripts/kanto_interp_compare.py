"""補間方法の比べ(薄板スプラインでよいかの確かめ)。
1. 内側の地点を1つずつ隠し、残りの地点から値を当てたときの誤差を、5つの補間方法で比べる(気温、南風成分 V、東風成分 U。11〜3月の全時刻と、300事例の期間中)。
   クリギングは、事例の期間中の全時刻から作った1つの指数型バリオグラムを使う通常クリギング。
2. 事例の期間中から無作為に選んだ400時刻で、補間方法だけを替えて前線の線を引き、位置のずれを比べる(温度傾度のしきい値は薄板スプラインで決めた値のまま)。
使い方: python3 kanto_interp_compare.py <hourly.pkl> <stations.csv> <data>"""
import sys,pickle
from multiprocessing import Pool
import numpy as np,pandas as pd
from scipy.interpolate import RBFInterpolator,LinearNDInterpolator
from scipy.spatial import ConvexHull,cKDTree
from scipy.spatial.distance import cdist
from scipy.optimize import curve_fit
import kanto_grid as K,kanto_front_line as FL,kanto_profile_runs as PR
from kanto_common import load_stations
PK,SC,D=sys.argv[1:4]
A=pickle.load(open(PK,'rb')); S=load_stations(SC); N=[n for n in S if n in A]; xy=K.station_xy(S,N); mask=K.make_mask(xy); THR=PR.threshold(D)
SPN=pd.read_csv(f'{D}/speed_spans.csv',parse_dates=['start','end']); EH=pd.DatetimeIndex(sorted({t for e in SPN.itertuples() for t in pd.date_range(e.start,e.end,freq='h')}))
IDX=pd.date_range('2009-11-01 01:00','2025-04-01',freq='h'); IDX=IDX[IDX.month.isin([11,12,1,2,3])]
A={n:A[n][~A[n].index.duplicated()][['temp','ws','wd']].reindex(IDX) for n in N}
T=np.stack([A[n].temp.values for n in N],1).astype(float); ws=np.stack([A[n].ws.values for n in N],1).astype(float); wd=np.radians(np.stack([A[n].wd.values for n in N],1).astype(float)); V=np.where(ws==0,0,-ws*np.cos(wd)); U=np.where(ws==0,0,-ws*np.sin(wd)); ine=IDX.isin(EH)
def vgm(Z):
    Z=Z[np.isfinite(Z).all(1)]; d=cdist(xy,xy); iu=np.triu_indices(len(xy),1); g=((Z[:,iu[0]]-Z[:,iu[1]])**2).mean(0)/2; d=d[iu]; b=np.arange(0,161,10); k=np.digitize(d,b); x=np.array([d[k==i].mean() for i in range(1,len(b)) if (k==i).any()]); y=np.array([g[k==i].mean() for i in range(1,len(b)) if (k==i).any()])
    f=lambda h,n,s,a:n+s*(1-np.exp(-h/a)); p,_=curve_fit(f,x,y,p0=[.3,y.max(),50],bounds=([0,0,5],[y.max(),50*y.max(),1000])); return p
VP={'T':vgm(T[ine]),'V':vgm(V[ine]),'U':vgm(U[ine])}
def wk(X,Q,p):
    n=len(X); g=lambda h:np.where(h>0,p[0]+p[1]*(1-np.exp(-h/p[2])),0); M=np.ones((n+1,n+1)); M[:n,:n]=g(cdist(X,X)); M[n,n]=0; r=np.ones((n+1,len(Q))); r[:n]=g(cdist(X,Q)); return np.linalg.solve(M,r)[:n].T
def weights(m,X,Q,v='T'):
    I=np.eye(len(X))
    if m=='薄板スプライン': return RBFInterpolator(X,I,kernel='thin_plate_spline',smoothing=K.SMOOTH)(Q)
    if m=='クリギング': return wk(X,Q,VP[v])
    if m=='三角形の線形補間':
        w=LinearNDInterpolator(X,I)(Q); b=np.isnan(w).any(1); w[b]=np.nan; return w
    d=cdist(Q,X)
    if m=='最寄りの地点': return I[d.argmin(1)]
    if m=='距離の逆数の重み': w=1/np.maximum(d,1e-6)**2; return w/w.sum(1,keepdims=True)
MT=['最寄りの地点','距離の逆数の重み','三角形の線形補間','クリギング','薄板スプライン']
LW={m:{v:weights(m,xy,np.c_[K.GX[mask],K.GY[mask]],v) for v in 'TVU'} for m in ('三角形の線形補間','クリギング','薄板スプライン')}
def lines(a):
    i,m=a; o=[]
    for v,Z in (('T',T),('V',V),('U',U)): g=np.full(K.GX.shape,np.nan); g[mask]=LW[m][v]@Z[i]; o.append(g)
    if m=='三角形の線形補間': o=[np.where(mask,x,np.nan) for x in o]
    L=[l['xy'] for l in FL.lines(*o,THR)]; return (np.concatenate(L) if L else None)
if __name__=='__main__':
    print('variogram',{k:v.round(2).tolist() for k,v in VP.items()}); hull=set(ConvexHull(xy).vertices); inn=[i for i in range(len(N)) if i not in hull]; ok=np.isfinite(T).all(1)
    for v,Z in (('T',T),('V',V),('U',U)):
        k=np.isfinite(Z).all(1); R={}
        for m in MT:
            e=[]
            for i in inn:
                o=[j for j in range(len(N)) if j!=i]; w=weights(m,xy[o],xy[i:i+1],v)[0]; e.append(Z[k][:,o]@w-Z[k][:,i])
            e=np.array(e); f=ine[k]; R[m]=dict(全時刻RMSE=np.sqrt(np.nanmean(e**2)),事例RMSE=np.sqrt(np.nanmean(e[:,f]**2)),事例MAE=np.nanmean(abs(e[:,f])),事例の偏り=np.nanmean(e[:,f]))
        print(v,'内側',len(inn),'時刻',k.sum(),'事例',ine[k].sum()); print(pd.DataFrame(R).T.round(2).to_string())
    c=np.flatnonzero(ine&np.isfinite(T).all(1)&np.isfinite(V).all(1)&np.isfinite(U).all(1)); s=np.random.default_rng(0).choice(c,min(400,len(c)),replace=False); ms=list(LW)
    with Pool(4) as p: r=p.map(lines,[(i,m) for m in ms for i in s],chunksize=20)
    r={m:r[j*len(s):(j+1)*len(s)] for j,m in enumerate(ms)}; B=r['薄板スプライン']
    for m in ms:
        h=np.array([x is not None for x in r[m]]); hb=np.array([x is not None for x in B]); d=[np.median(cKDTree(y).query(x)[0]) for x,y in zip(B,r[m]) if x is not None and y is not None]; print(m,'線あり',h.sum(),'/',len(s),'両方',(h&hb).sum(),'/',hb.sum(),'位置の差km 中央',np.median(d).round(1),'90%',np.percentile(d,90).round(1))
