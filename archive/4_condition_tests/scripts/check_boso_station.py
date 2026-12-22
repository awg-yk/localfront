"""試し(2026-12-22): 千葉県の観測点を1つずつ外したときの線の切れ方(520時刻)。使い方: python3 check_boso_station.py <hourly.pkl>"""
import sys; sys.path.insert(0,'.')
import pickle,numpy as np,pandas as pd
from multiprocessing import Pool
import kanto_grid as K
from kanto_common import load_stations
E=pd.read_csv('../data/profile_events.csv',parse_dates=['start','end']); hrs=pd.DatetimeIndex(sorted({t for a,b in zip(E.start,E.end) for t in pd.date_range(a,b,freq='h')})); print('全時刻',len(hrs)); H=hrs[np.sort(np.random.default_rng(0).choice(len(hrs),520,replace=False))]
A=pickle.load(open(sys.argv[1],'rb')); S=load_stations('../data/kanto_amedas_stations_alt200.csv'); N=[n for n in S if n in A]; XY=K.station_xy(S,N); MASK=K.make_mask(XY)
g=lambda k:np.array([A[n][k][~A[n].index.duplicated()].reindex(H).values for n in N]).T
T,ws,wd=g('temp'),g('ws'),np.radians(g('wd')); V=np.where(ws==0,0,-ws*np.cos(wd)); U=np.where(ws==0,0,-ws*np.sin(wd)); del A
B=(K.GY/K.KY+36<35.55)&(K.GX/K.KX+140>139.8) if abs(K.GY).max()<1000 else None   # 房総(35.55N より南、東京湾より東)
VAR={'そのまま':[],'坂畑':['坂畑'],'牛久':['牛久'],'坂畑+牛久':['坂畑','牛久'],'木更津':['木更津'],'茂原':['茂原'],'鴨川':['鴨川'],'(比較)佐倉':['佐倉'],'(比較)我孫子':['我孫子']}
def one(a):
    i,v=a; k=np.array([n not in VAR[v] for n in N]); F=K.interp(XY[k],T[i][k],MASK); Vg=K.interp(XY[k],V[i][k],MASK); Ug=K.interp(XY[k],U[i][k],MASK); G,TFP,nx,ny=K.gradients(F); o=[i,v]
    for th in (21.6,13.0):
        L=[r for r in K.front_runs(G,TFP,nx,ny,Vg,th,50,U=Ug) if K.wind_ok(r)]
        lat=np.concatenate([r['xy'][:,1]/K.KY+36 for r in L]) if L else np.array([]); lon=np.concatenate([r['xy'][:,0]/K.KX+140 for r in L]) if L else np.array([])
        o+=[len(L),sum(((r['xy'][:,1]/K.KY+36<35.55)&(r['xy'][:,0]/K.KX+140>139.8)).mean()>.5 for r in L)]
    return o
if __name__=='__main__':
    x=T-np.array([np.nanmean(T[:,np.argsort(np.hypot(*(XY-XY[j]).T))[1:5]],axis=1) for j in range(len(N))]).T; m=pd.DataFrame(dict(n=N,近所との差=np.nanmedian(x,0),ばらつき=np.nanstd(x,0))); print(m[m.n.isin(['坂畑','牛久','木更津','茂原','鴨川','勝浦','館山','千葉','佐倉','横芝光'])].round(2).to_string(index=False)); print('全地点で差が大きい順',m.assign(a=m.近所との差.abs()).sort_values('a',ascending=False).head(10)[['n','近所との差','ばらつき']].round(2).values.tolist())
    with Pool(4) as p: R=pd.DataFrame(p.map(one,[(i,v) for i in range(len(H)) for v in VAR],chunksize=20),columns=['i','外す','n5','b5','n20','b20'])
    o=R.groupby('外す').apply(lambda q:pd.Series({'5%:線が2本以上%':(q.n5>=2).mean()*100,'5%:線なし%':(q.n5==0).mean()*100,'5%:房総の線%':(q.b5>0).mean()*100,'20%:線が2本以上%':(q.n20>=2).mean()*100,'20%:線なし%':(q.n20==0).mean()*100,'20%:房総の線%':(q.b20>0).mean()*100})).reindex(list(VAR)).round(1); print(o.to_string())
    b=R[R.外す=='そのまま']; print('線2本以上の時刻のうち、房総の線を含む割合 5%',round((b.b5[b.n5>=2]>0).mean(),2),'20%',round((b.b20[b.n20>=2]>0).mean(),2))
