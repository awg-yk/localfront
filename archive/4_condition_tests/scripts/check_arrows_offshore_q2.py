import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd, pickle
from multiprocessing import Pool
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_speed as KS, kanto_speed_map as M
SPD=sys.argv[1]; D='../data'
LA=(35.975,36.525); LO=(138.9,139.525)
cap={}
_f=K.front_runs
def fr(*a,**k):
    r=_f(*a,**k); cap['core']=[q['xy'] for q in r if K.wind_ok(q)]; return r
K.front_runs=fr
def one(arg):
    e,s,f=arg; out=[]; st=[]; H=pd.date_range(s,f,freq='h'); core=[]
    for t in H: cap.clear(); st.append(KS.hour_state(t)); core.append(cap.get('core'))
    for i,(A,B) in enumerate(zip(st[:-1],st[1:])):
        if not(A and B): continue
        ok=np.isfinite(A['n']).all(1); d,j=cKDTree(B['P']).query(A['P'][ok],distance_upper_bound=40.); m=np.isfinite(d)
        if m.sum()<KS.NMIN or ok.sum()<KS.NMIN: continue
        pa,n=A['P'][ok][m],A['n'][ok][m]; v=-((B['P'][j[m]]-pa)*n).sum(1)
        dc=cKDTree(np.concatenate([KS.resample(q) for q in core[i]])).query(pa)[0]
        la=pa[:,1]/K.KY+36; lo=pa[:,0]/K.KX+140
        out.append(pd.DataFrame(dict(e=e,t=H[i],la=la,lo=lo,v=v,nx=n[:,0],ny=n[:,1],dc=dc)))
    return pd.concat(out) if out else None
if __name__=='__main__':
    sp=pd.read_csv(D+'/speed_spans.csv',parse_dates=['start','end'])
    with Pool(4,initializer=M.init,initargs=(SPD+'/hourly.pkl',D+'/kanto_amedas_stations_alt200.csv',D)) as p: R=pd.concat([r for r in p.imap_unordered(one,[(int(r.event),r.start,r.end) for r in sp.itertuples()],chunksize=3) if r is not None])
    R.to_pickle(SPD+'/q/pts.pkl'); print(len(R))
