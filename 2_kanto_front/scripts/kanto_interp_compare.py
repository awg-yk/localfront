"""補間方法の比べ(薄板スプラインでよいかの確かめ)。
1. 内側の地点を1つずつ隠し、残りの地点から値を当てたときの誤差を、いくつかの補間方法で比べる(気温、南風成分 V、東風成分 U。11〜3月の全時刻と、300事例の期間中)。
   クリギングは、事例の期間中の全時刻から作った1つの指数型バリオグラムを使う通常クリギング。
2. 事例の期間中から無作為に選んだ400時刻で、補間方法だけを替えて前線の線を引き、位置のずれを比べる。温度傾度のしきい値は、今の値(薄板スプラインの上位20%)のままと、補間ごとの上位20%に合わせた値(1500時刻の標本での比で換算)の2通り。
Barnes 2回: Barnes の客観解析を2回かける方法。重み exp(-r²/κ)、κ=5.052(2Δn/π)²、2回目は κ を γ 倍にして、1回目の残差を足す(Koch et al. 1983 の定め方)。
使い方: python3 kanto_interp_compare.py <hourly.pkl> <stations.csv> <data> [図の出力先 図にする時刻]"""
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
NN=np.sort(cdist(xy,xy),1)[:,1].mean(); AR=np.sqrt(ConvexHull(xy).volume)*(1+np.sqrt(len(xy)))/(len(xy)-1)
BN={f'Barnes 2回(Δn={d:.0f} km、γ={g})':(d,g) for d in (NN,AR) for g in (.2,.3)}      # 地点間隔 Δn = 最寄りの地点までの平均 / 面積から求めた間隔
def weights(m,X,Q,v='T'):
    I=np.eye(len(X))
    if m=='薄板スプライン': return RBFInterpolator(X,I,kernel='thin_plate_spline',smoothing=K.SMOOTH)(Q)
    if m=='クリギング': return wk(X,Q,VP[v])
    if m=='三角形の線形補間':
        w=LinearNDInterpolator(X,I)(Q); b=np.isnan(w).any(1); w[b]=np.nan; return w
    d=cdist(Q,X)
    if m in BN:
        dn,g=BN[m]; k=5.052*(2*dn/np.pi)**2; W=lambda d,k:(lambda w:w/w.sum(1,keepdims=True))(np.exp(-d**2/k)); return W(d,k)+W(d,g*k)@(I-W(cdist(X,X),k))
    if m=='最寄りの地点': return I[d.argmin(1)]
    if m=='距離の逆数の重み': w=1/np.maximum(d,1e-6)**2; return w/w.sum(1,keepdims=True)
MT=['最寄りの地点','距離の逆数の重み','三角形の線形補間',*BN,'クリギング','薄板スプライン']
LW={m:{v:weights(m,xy,np.c_[K.GX[mask],K.GY[mask]],v) for v in 'TVU'} for m in ('三角形の線形補間',*BN,'クリギング','薄板スプライン')}
def grid(m,v,z): g=np.full(K.GX.shape,np.nan); g[mask]=LW[m][v]@z; return g
RS=np.random.default_rng(1).choice(np.flatnonzero(np.isfinite(T).all(1)),1500,replace=False); PC={m:np.nanpercentile(np.stack([K.gradients(grid(m,'T',T[i]))[0] for i in RS]),80) for m in LW}; TH={m:{'同じ値':THR,'上位20%':THR*PC[m]/PC['薄板スプライン']} for m in LW}
def lines(a):
    i,m,q=a; o=[grid(m,v,Z[i]) for v,Z in (('T',T),('V',V),('U',U))]; L=[l['xy'] for l in FL.lines(*o,TH[m][q])]; return (np.concatenate(L) if L else None)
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
    J=[(m,q) for q in ('同じ値','上位20%') for m in ms]
    with Pool(4) as p: r=p.map(lines,[(i,m,q) for m,q in J for i in s],chunksize=20)
    r={a:r[j*len(s):(j+1)*len(s)] for j,a in enumerate(J)}; B=r[('薄板スプライン','同じ値')]; R=[]
    for m,q in J:
        x=r[(m,q)]; d=[np.median(cKDTree(y).query(b)[0]) for b,y in zip(B,x) if b is not None and y is not None]; R.append(dict(補間=m,しきい値=q,値=TH[m][q],線のある時刻=sum(y is not None for y in x),薄板と両方=len(d),位置の差km中央=np.median(d),位置の差km90=np.percentile(d,90)))
    print(f'前線の線({len(s)}時刻)'); print(pd.DataFrame(R).round(1).to_string(index=False))
    if len(sys.argv)>4:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams['font.family']='IPAGothic'
        t=pd.Timestamp(sys.argv[5]); i=IDX.get_loc(t); b=list(BN); P=[('薄板スプライン','同じ値','薄板スプライン(今の方法)'),(b[0],'上位20%','2-pass Barnes(地点間隔 16 km、γ=0.2)'),(b[3],'上位20%','2-pass Barnes(地点間隔 24 km、γ=0.3)')]; lo,hi=np.floor(np.nanmin(T[i])),np.ceil(np.nanmax(T[i])); base=lines((i,'薄板スプライン','同じ値'))
        fig,ax=plt.subplots(1,3,figsize=(15,6.6),constrained_layout=True)
        for a,(m,q,l) in zip(ax,P):
            F=grid(m,'T',T[i]); c=a.pcolormesh(K.LON,K.LAT,F,cmap='RdYlBu_r',vmin=lo,vmax=hi,shading='nearest'); a.contour(K.LON,K.LAT,F,np.arange(lo,hi+1),colors='#5c4a3a',linewidths=.8)
            for Z,k,w in ((base,'#888',2),(lines((i,m,q)),'k',4)):
                if Z is not None and not (m=='薄板スプライン' and w==2):
                    for z in np.split(Z,np.flatnonzero(np.hypot(*np.diff(Z,axis=0).T)>5)+1): a.plot(140+z[:,0]/K.KX,36+z[:,1]/K.KY,color=k,lw=w,ls='--' if w==2 else '-')
            a.scatter(140+xy[:,0]/K.KX,36+xy[:,1]/K.KY,s=14,c='k',zorder=3); g=np.nanmax(K.gradients(F)[0]); a.set_title(f'{l}\n温度傾度の最大 {g:.0f} ℃/100 km',fontsize=14); a.set_aspect(1/np.cos(np.radians(36))); a.set_xticks([139,140,141]); a.set_yticks([35,36,37])
        fig.colorbar(c,ax=ax,shrink=.7,label='気温(℃)'); fig.suptitle(f'補間方法による違い({t:%Y-%m-%d %H時})。黒い線 = 前線の線、灰色の破線 = 薄板スプラインの線、点 = 観測点',fontsize=15); fig.savefig(sys.argv[4],dpi=110,facecolor='white')
