"""判定済みの事例ごとに、各条件の「6時間以上続けて満たすための限界の値」(これより厳しくすると、その条件1つで事例を落とす)を求める"""
import sys,pickle; sys.path.insert(0,'.')
from multiprocessing import Pool
import numpy as np,pandas as pd
import kanto_grid as K
from kanto_common import load_stations
from kanto_profile_runs import flags,threshold
from kanto_profile_eval import truth
from kanto_profile_events import is_boso
from kanto_grid_cells import event_spans
SP=sys.argv[1]; D='../data'; PCT=(5,10,20,30,40,50,60,70); one=pd.Timedelta('1h'); f=flags(D); T=truth(D)
X=pd.read_csv(D+'/trial/event_exclusions.csv',parse_dates=['start','end']).set_index('event'); B=pd.read_csv(D+'/event_exclusions.csv',parse_dates=['start','end']).set_index('event')
Y=pd.read_csv(D+'/event_numbers.csv',parse_dates=['start','end']).set_index('no'); sp=lambda e:(X if e in X.index else Y).loc[e]
ev=[]
for g,k in (('局地20','局地(以前)'),('CADよい5','CADよい'),('総観15','総観(以前)'),('違う10','違う(以前)'),('日:前線','日:前線'),('日:違う','日:違う'),('CAD85','CAD85')): ev+=[(k,r.start,r.end,i) for i,r in T[g].iterrows()]
for k,L in (('局地(新)',(85,91,108,160,22,79,126,187,159,165,222,166,176,249,261,56,162,170,69,77,99,192)),('総観(新)',(72,98,16,12,39,70,58,193,97,246,172)),('違う(新)',(5,30,168,270))): ev+=[(k,sp(e).start,sp(e).end,e) for e in L]
E=pd.DataFrame(ev,columns=['g','start','end','id']); PAD=2*one
H=pd.DatetimeIndex(sorted({t for a,b in zip(E.start,E.end) for t in pd.date_range(a-PAD,b+PAD,freq='h')}&set(f.index)))
A=pickle.load(open(SP+'/hourly.pkl','rb')); S=load_stations('../data/kanto_amedas_stations_alt200.csv'); N=[n for n in S if n in A]; xy=K.station_xy(S,N); mask=K.make_mask(xy)
q=lambda k:np.array([A[n][k][~A[n].index.duplicated()].reindex(H).values for n in N]).T
Tm,ws,wd=q('temp'),q('ws'),np.radians(q('wd')); Vs,Us=np.where(ws==0,0,-ws*np.cos(wd)),np.where(ws==0,0,-ws*np.sin(wd)); del A
THR=[threshold(D,p) for p in PCT]
def one_(i):
    F,V,U=(K.interp(xy,z[i],mask) for z in (Tm,Vs,Us)); G,TF,nx,ny=K.gradients(F)
    return [(H[i],p,r['len_km'],max(r['dv'],r['de'])) for p,th in zip(PCT,THR) for r in K.front_runs(G,TF,nx,ny,V,th,20,U=U) if not is_boso(r['xy'])]
if __name__=='__main__':
    print(dict(zip(PCT,np.round(THR,1))),len(H),flush=True)
    with Pool(4) as p: R=pd.DataFrame([x for r in p.imap(one_,range(len(H)),chunksize=16) for x in r],columns=['t','pct','len','w'])
    R.to_pickle(SP+'/min/runs.pkl'); 
    m=lambda q,c:q.groupby('t')[c].max().reindex(H).fillna(-99)
    s={'傾度(上位%)':-R[(R.len>=50)&(R.w>=2)].groupby('t').pct.min().reindex(H).fillna(999),'長さ':m(R[(R.pct==40)&(R.w>=2)],'len'),'風の差':m(R[(R.pct==40)&(R.len>=50)],'w'),
       '勝浦上空':f.katm.reindex(H).fillna(99),'熊谷上空':f.kum.reindex(H).fillna(99),'熊谷地上_南':-f.sfc.reindex(H).fillna(-99),'熊谷地上_東':f.sfcu.reindex(H).fillna(99)}
    def crit(x,n=6):
        best=-999
        for c in np.unique(x):
            if len(event_spans(x>=c,min_h=n)): best=c
            else: break
        return best
    for k,x in s.items():
        E[k]=[crit(x[a-PAD:b+PAD]) for a,b in zip(E.start,E.end)]
        if k in('傾度(上位%)','熊谷地上_南'): E[k]=-E[k]
    E.to_pickle(SP+'/min/crit.pkl'); pd.options.display.width=250
    print(E[E.g!='CAD85'].round(1).to_string())
