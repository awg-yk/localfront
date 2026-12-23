"""全時刻(11〜3月)の前線形成関数の線(上位20%・50 km 以上)を書き出す。kanto_profile_runs.py が計算しない時刻だけを計算して足す(試しで使った。パスは作業フォルダのもの)"""
import sys,pickle; sys.path.insert(0,'.')
from multiprocessing import Pool
import numpy as np,pandas as pd,kanto_grid as K,kanto_front_line as FL,kanto_profile_runs as PR
from kanto_common import load_stations
SP='/tmp/claude-0/s/873428040939/scratchpad/'; D=SP+'trial/data'; f=PR.flags(D); H0=f.index[((f.kum>=0)|f.kum.isna())&~(f.sfc>=2)]; H=f.index.difference(H0); print(len(H),flush=True)
A=pickle.load(open(SP+'hourly.pkl','rb')); S=load_stations('../data/kanto_amedas_stations_alt200.csv'); N=[n for n in S if n in A]; PR.xy=K.station_xy(S,N); PR.mask=K.make_mask(PR.xy); g=lambda k:np.array([A[n][k][~A[n].index.duplicated()].reindex(H).values for n in N]).T; T,ws,wd=g('temp'),g('ws'),np.radians(g('wd'))
PR.T=T; PR.H=H; PR.Vs=np.where(ws==0,0,-ws*np.cos(wd)); PR.Us=np.where(ws==0,0,-ws*np.sin(wd)); PR.THR=[PR.threshold(D,p) for p in PR.PCT]; del A
if __name__=='__main__':
    with Pool(4) as p: R=[x[:11] for r in p.imap(PR.one,range(len(H)),chunksize=32) for x in r]
    d=pd.DataFrame(R,columns=['t','pct','ty','len','G','dv','de','lat','lon','nx','ny']); d=d[(d.pct==20)&(d.len>=50)]; a=pd.read_csv(D+'/profile_runs.csv.gz',parse_dates=['t']); a=a[(a.pct==20)&(a.len>=50)]; pd.concat([a,d]).sort_values('t').to_csv(SP+'foot/lines_all.csv.gz',index=False); print('done',len(a),len(d))
