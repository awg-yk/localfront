"""前線ラインの引き方9通りの比べ(2026-12-28、ユーザー「もっといい方法はありますかね?」)。線を引くのに使わない、地点の観測値そのもので、線の両側 25 km の地点の平均の差を見る: dT = 気温差(℃)、dW = 線に直角な風の差(m/s。大きいほど両側から風が集まる)、sep・sepW = ばらつきで割った差、mis = 風が線から離れる向きの地点の割合。
使い方: python3 kanto_line_method_compare.py <hourly.pkl> <地点.csv> <data> [何時刻おきか]"""
import sys, pickle
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_front_line as FL, kanto_path_line_test as PL
from kanto_common import load_stations
val = PL.val


def load(HP, SPT, D):
    P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = K.station_xy(S, N); E = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end']); H = pd.DatetimeIndex(sorted({t for a, b in zip(E.start, E.end) for t in pd.date_range(a, b, freq='h')}))
    g = lambda k: np.array([P[n][k][~P[n].index.duplicated()].reindex(H).values for n in N], float).T; T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); return dict(xy=xy, mask=K.make_mask(xy), H=H, T=T, V=np.where(ws == 0, 0, -ws * np.cos(wd)), U=np.where(ws == 0, 0, -ws * np.sin(wd)))


def ridge(p,b):
    """F の尾根: 気温の傾きの向きに見て F が極大の線(dF/dn = 0)。b に一番近いもの"""
    H=FL.smooth(p['H'],5); Hy,Hx=np.gradient(H,K.DY,K.DX); _,_,nx,ny=K.gradients(p['T']); Z=Hx*nx+Hy*ny; o=[]
    for q in FL.contour(np.where(np.isfinite(Z),Z,np.nan),0.0,50,FL.Field(p['T'],p['T'])):
        h=val(H,q); d=np.c_[val(nx,q),val(ny,q)]; up=val(H,q)>np.fmax(val(H,q+5*d),val(H,q-5*d)); on=FL.bridge(q,(h>0)&up)
        o+=[q[i:j] for i,j in FL.spans(on) if FL.length(q[i:j])>=50]
    return min(o,key=lambda q:np.median(cKDTree(q).query(b)[0]),default=None)
def score(i,q,b,wn,p,Cv):
    n=PL.normal(q,b,wn); d,j=cKDTree(q).query(xy); s=((xy-q[j])*n[j]).sum(1); inn=(j>0)&(j<len(q)-1); T,V,U=C['T'][i],C['V'][i],C['U'][i]; vn=U*n[j,0]+V*n[j,1]; ok=inn&np.isfinite(T)&np.isfinite(vn); o={}
    for R in (25,):
        w,c=ok&(s>0)&(s<=R),ok&(s<0)&(s>=-R)
        if w.sum()>=3 and c.sum()>=3: o.update(dT=T[w].mean()-T[c].mean(),dW=vn[c].mean()-vn[w].mean(),mis=np.mean(np.r_[vn[w]>0,vn[c]<-0]),sep=(T[w].mean()-T[c].mean())/np.sqrt((T[w].var()+T[c].var())/2+.25),sepW=(vn[c].mean()-vn[w].mean())/np.sqrt((vn[w].var()+vn[c].var())/2+.25))
    r=np.unwrap(np.arctan2(*np.gradient(q,axis=0).T[::-1])); return dict(o,q=q,cv=np.nanmean(val(Cv,q)),F=np.nanmean(val(p['H'],q)),len=FL.length(q),bend=np.degrees(abs(np.diff(r)).sum())/FL.length(q)*100,sh=np.median(cKDTree(b).query(q)[0]),wT=np.nanmax(val(p['T'],q))-np.nanmin(val(p['T'],q)))
def one(i):
    t=C['H'][i]
    if t not in PK: return None
    F,V,U=[K.interp(xy,C[k][i],C['mask']) for k in 'TVU']; L=FL.lines(F,V,U,0,pick=PK[t], move=False)
    if not L: return None
    m=L[0]; p=FL.prepare(F,V,U); v,u=FL.smooth(V,10),FL.smooth(U,10); Cv=-(np.gradient(u,K.DX,axis=1)+np.gradient(v,K.DY,axis=0))*100; b=m['xy']; near=lambda L:min((x['xy'] for x in L),key=lambda q:np.median(cKDTree(q).query(b)[0]),default=None); pt=lambda dt,H=p['H']:PL.path(b,m['c'],p['T'],H,dt)
    Q={'今(等温線)':b,'帯の真ん中(以前)':near(FL.band_lines(F,V,U,0)),'Fの尾根':ridge(p,b),'道±1℃':pt(1),'道±2℃':pt(2),'道±3℃':pt(3),'道 制限なし':pt(99),'道±1℃ 収束':pt(1,np.where(np.isfinite(Cv),Cv,np.nan)),'道±2℃ 収束':pt(2,Cv)}
    return t,{k:None if q is None or len(q)<4 else score(i,q,b,m['wn'],p,Cv) for k,q in Q.items()}
if __name__ == '__main__':
    C = load(*sys.argv[1:4]); xy = C['xy']; PK = FL.picks(sys.argv[3]); ST = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    with Pool(4) as P: R=[r for r in P.imap(one,range(0,len(C['H']),ST),chunksize=20) if r]
    X=dict(R); D={}
    ks=list(R[0][1]); good=[r[1] for r in R if all(x and 'dT' in x for x in r[1].values())]; print(len(R),'全方法で比べられる',len(good))
    for k in ks:
        a=[np.median(cKDTree(X[t-pd.Timedelta('1h')][k]['q']).query(r[k]['q'])[0]) for t,r in R if t-pd.Timedelta('1h') in X and r[k] and X[t-pd.Timedelta('1h')][k]]
        D[k]={'線なし%':100*np.mean([r[1][k] is None for r in R]),**{n:np.mean([g[k][n] for g in good]) for n in ('dT','dW','sep','sepW','mis','cv','F','bend')},**{n:np.median([g[k][n] for g in good]) for n in ('len','sh','wT')},'1h離れ':np.median(a) if a else np.nan,'>20':np.mean(np.array(a)>20)*100 if a else np.nan}
    print(pd.DataFrame(D).T.round(2).to_string())
