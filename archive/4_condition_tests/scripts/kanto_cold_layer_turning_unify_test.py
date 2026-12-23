import pandas as pd,numpy as np,sys; sys.path.insert(0,'.')
from kanto_profile_runs import flags
X=pd.read_csv(f'/tmp/claude-0/s/873428040939/scratchpad/q/synfeat_turn.csv',index_col=0,parse_dates=['start','end']); f=flags('../data'); T=X['熊谷 300〜3000']
k=((f.dep>=1200)&(f.cu>0)).astype(float).where(f.dep.notna()); k2=(f.dep>=1200).astype(float).where(f.dep.notna())
nw=pd.Series([k[a:b].mean()>=.5 for a,b in zip(X.start,X.end)],X.index); th=pd.Series([k2[a:b].mean()>=.5 for a,b in zip(X.start,X.end)],X.index); un=th&~(T>=90)
print('厚い事例(1200 m以上が半分以上)',int(th.sum())); print(X[th].assign(t=T,nw=nw,un=un)[['start','truth','cadx','now','nc','cu','t','nw','un']].round(1).to_string())
print('今の条件(北西)と、回り方の条件で結果が違う', X.index[nw!=un].tolist()); p=(X.nc>=1.5)&~(T>=90); print('気圧差で外れる24のうち厚い',X.index[p&X.now&th].tolist(), 'CAD18のうち厚い',X.index[X.cadx&X.now&th].tolist())
d=pd.Series([f.dep[a:b].mean() for a,b in zip(X.start,X.end)],X.index); print('気圧差で外れる24の寒気の厚さの中央値',d[p&X.now].median())
