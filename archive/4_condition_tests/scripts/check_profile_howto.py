"""同じ条件で、時刻ごとに判定するか、事例の中央値で判定するかなどの比べ。使い方: python3 check_profile_howto.py <作業用フォルダ>"""
import sys; sys.path.insert(0,'.')
import numpy as np,pandas as pd
from kanto_profile_eval import truth,hit,events
from kanto_profile_runs import flags
D='../data'; T=truth(D); f=flags(D); R=pd.read_csv(D+'/profile_runs.csv.gz',parse_dates=['t']); R=R[(R.len>=50)&((R.dv>=2)|(R.de>=2))]; z=np.load(D+'/nm_runs.npz'); t0=pd.to_datetime(z['t']); w0=((z['dv']>=2)|(z['de']>=2))&(z['len']>=50)
X=pd.read_csv(D+'/event_exclusions.csv',parse_dates=['start','end']); T['南風なし21']=X[X.excluded=='上空に南風なし']; h=pd.Timedelta('1h')
C=X[X.cad]; T['今のCAD9']=C
line={p:np.asarray(f.index.isin(R[R.pct==p].t)) for p in (10,20,30)}; line['10全']=np.asarray(f.index.isin(t0[(z['k']==0)&w0])); line['5全']=np.asarray(f.index.isin(t0[(z['k']==1)&w0]))
blk=(f.index.to_series().diff()!=h).cumsum().values; sm=lambda g,n:g.groupby(blk).transform(lambda s:s.rolling(n,center=True,min_periods=1).median())
o=[]; S={}
def add(nm,E):
    E=E.copy(); E['new']=[not bool(((X.start<=y)&(X.end>=x)).any()) for x,y in zip(E.start,E.end)]; S[nm]=E; o.append(dict(条件=nm,事例=len(E),新しい=int(E.new.sum()),時間中央=((E.end-E.start)/h+1).median() if len(E) else 0,**{k:hit(E,v) for k,v in T.items()}))
ge=lambda s,a:(s>=a)|s.isna()
for p in (10,20,30):
    add(f'{p}% 毎時',events((ge(f.kat,3)&ge(f.kum,1)&~(f.sfc>=1)).values&line[p],f.index,6))
    g=sm(f,3); add(f'{p}% 3時間の中央値でならす',events((ge(g.kat,3)&ge(g.kum,1)&~(g.sfc>=1)).values&line[p],f.index,6))
for p in ('5全','10全',20,30):
    E=events(line[p],f.index,6); m=pd.DataFrame([f[a:b].median() for a,b in zip(E.start,E.end)]).reset_index(drop=True); k=ge(m.kat,3)&ge(m.kum,1)&~(m.sfc>=1); add(f'{p} 事例の中央値で判定',E[k.values].reset_index(drop=True))
    fr=[(lambda q:(ge(q.kat,3)&ge(q.kum,1)&~(q.sfc>=1)).mean())(f[a:b]) for a,b in zip(E.start,E.end)]; add(f'{p} 半分以上の時刻で',E[np.array(fr)>=.5].reset_index(drop=True))
pd.set_option('display.width',300); pd.set_option('display.unicode.east_asian_width',True); print(pd.DataFrame(o).to_string(index=False)); pd.to_pickle(S,sys.argv[1]+'/S.pkl')
