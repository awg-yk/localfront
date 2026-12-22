"""試し(2026-12-22): 上空の観測の抜け(乾燥)と、線の飛び飛び・気温分布のまばらさ・判定との関係。M.pkl(毎時の抜けの割合)を作業用フォルダに書く。2_kanto_front/ から実行。"""
import pandas as pd,numpy as np,pickle
from scipy.stats import spearmanr,mannwhitneyu
P=pd.read_csv('data/profile_hourly.csv.gz',index_col=0,parse_dates=True); Z=range(300,3001,300)
ok={s:P[[f'{k}_v{z}' for z in Z]].notna() for s,k in(('勝浦','kat'),('熊谷','kum'))}
run={s:ok[s].any(axis=1).rolling(25,center=True,min_periods=1).max()>0 for s in ok}   # 前後12時間に何か観測があれば装置は動いているとみなす
M=pd.DataFrame({s:(1-ok[s].mean(axis=1)).where(run[s]) for s in ok}); M['平均']=M[['勝浦','熊谷']].mean(axis=1)
M['抜け900-3000勝浦']=(1-ok['勝浦'].iloc[:,2:].mean(axis=1)).where(run['勝浦']); M.to_pickle('/tmp/claude-0/s/873428040939/scratchpad/q/M.pkl'); print(M.describe().round(2).to_string())
A=pickle.load(open('/tmp/claude-0/s/873428040939/scratchpad/hourly.pkl','rb')); S=pd.read_csv('data/kanto_amedas_stations_alt200.csv').set_index('地点名'); N=[n for n in S.index if n in A]
T=pd.DataFrame({n:A[n].temp[~A[n].index.duplicated()].reindex(P.index) for n in N}); x=S.loc[N,'経度'].values*90; y=S.loc[N,'緯度'].values*111
# まばらさ: 各地点の気温と、近い4地点の平均との差の、関東60地点での標準偏差
d=np.hypot(x[:,None]-x,y[:,None]-y); np.fill_diagonal(d,1e9); nb=np.argsort(d,1)[:,:4]; R=T.values-np.nanmean(T.values[:,nb],axis=2); rough=pd.Series(np.nanstd(R,axis=1),index=P.index); rough.to_pickle('/tmp/claude-0/s/873428040939/scratchpad/q/rough.pkl')
print('毎時の相関 抜け vs まばらさ', {c:round(spearmanr(M[c],rough,nan_policy='omit')[0],2) for c in M})
b=pd.cut(M['平均'],[-.01,.1,.3,.5,1]); print(rough.groupby(b,observed=False).agg(['size','median']).round(2)); hr=rough.index.hour; night=(hr>=18)|(hr<=6); print('夜だけ',rough[night].groupby(b[night],observed=False).median().round(2).to_dict())
X=pd.read_csv('data/event_exclusions.csv',parse_dates=['start','end']); L=pd.read_csv('data/line_continuity.csv').set_index('event'); X['g']=X.label.map({'局地前線だけ':'局地','総観規模の前線の影響を受けた局地前線':'局地','総観規模の前線':'総観','局地前線ではない':'違う'}).fillna('-')
for nm,s in {**{c:M[c] for c in M},'まばらさ':rough}.items(): X[nm]=[s[a:b].mean() for a,b in zip(X.start,X.end)]
X['score']=X.event.map(L.score); c=list(M)+['まばらさ','score']; print(X.groupby('g')[c].median().round(2).to_string()); print('事例の相関(180)',X[X.excluded.isna()][c].corr(method='spearman').round(2).to_string())
for v in c: a,q=X[X.g=='局地'][v].dropna(),X[X.g=='違う'][v].dropna(); print(v,'局地vs違う p',round(mannwhitneyu(a,q).pvalue,3),'局地の最大',round(a.max(),2),'違う',sorted(q.round(2)))
E=pd.read_csv('data/profile_events.csv',parse_dates=['start','end'])
for nm,s in {'抜け':M['平均'],'まばらさ':rough}.items(): E[nm]=[s[a:b].mean() for a,b in zip(E.start,E.end)]
print(E.groupby('new')[['抜け','まばらさ']].describe().round(2).T.to_string())
