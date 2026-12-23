"""熊谷の北の11事例を、藤部の定義(暖気側に海からの風)と、線の位置の時間変化で見る"""
import sys; sys.path[:0]=['.','/tmp/claude-0/s/873428040939/scratchpad/min']
from north import *
n=pd.read_csv(D+'/trial/north_sample.csv',parse_dates=['start','end']); T_,K_=[A[s][~A[s].index.duplicated()].reindex(f.index) for s in ('館山','勝浦')]; c_=A['銚子'][~A['銚子'].index.duplicated()].reindex(f.index); ku=A['熊谷'][~A['熊谷'].index.duplicated()].reindex(f.index)
vs=lambda a:np.where(a.ws==0,0,-a.ws*np.cos(np.radians(a.wd)))
kw=dict(zip(('館','勝','銚'),(T_,K_,c_))); L=RR.sort_values('len').groupby('t')[['lat','lon','len']].last().reindex(f.index)
O=[]
for r in n.itertuples():
    a,b=r.start,r.end; w=lambda x:f'{x.ws[a:b].median():.0f}m/s 南{pd.Series(vs(x),f.index)[a:b].median():.0f}'
    ta=T_.ws.ge(5)&T_.wd.between(90,247.5); ch=c_.ws.ge(5)&c_.wd.between(67.5,225)
    O.append(dict(id=r.id,館山=w(T_),勝浦=w(K_),銚子=w(c_),藤部の海風の条件の時間=f'{int((ta|ch)[a:b].sum())}/{int((b-a)/pd.Timedelta("1h"))+1}',熊谷気温=f'{ku.temp[a]:.0f}→{ku.temp[b]:.0f}',館山気温=f'{T_.temp[a]:.0f}→{T_.temp[b]:.0f}',線の緯度=' '.join('-' if np.isnan(x) else f'{x:.2f}' for x in L.lat[a-pd.Timedelta('3h'):b])))
pd.options.display.width=260; print(pd.DataFrame(O).to_string(index=False))
