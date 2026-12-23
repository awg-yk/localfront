"""館山・勝浦が北寄りの風の事例(CAD など)を、銚子の風向・風速・気温差で分けられるか"""
import sys,pickle; sys.path[:0]=['.','/tmp/claude-0/s/873428040939/scratchpad/min']
from coastdir import *
A=pickle.load(open(SP+'/hourly.pkl','rb')); 
def get(s):
    a=A[s][~A[s].index.duplicated()].reindex(f.index); r=np.radians(a.wd); return pd.DataFrame(dict(ws=a.ws,T=a.temp,v=np.where(a.ws==0,0,-a.ws*np.cos(r)),u=np.where(a.ws==0,0,-a.ws*np.sin(r))),index=f.index)
Z={s:get(s) for s in ('銚子','水戸','館山','勝浦','熊谷','東京','つくば（館野）','千葉')}; del A
S_=F_['どちらかが 3以上で北寄りでない(v>=0)']; c,kg,tk=Z['銚子'],Z['熊谷'],Z['つくば（館野）']
dirn=lambda s,a,b:(lambda x:f"{N[int(round((np.degrees(np.arctan2(-x.u.mean(),-x.v.mean()))%360)/22.5))%16]}{x.ws.median():.0f}")(s[a:b])
N='北 北北東 北東 東北東 東 東南東 南東 南南東 南 南南西 南西 西南西 西 西北西 北西 北北西'.split()
def tab(q): return pd.DataFrame([dict(g=getattr(r,'g',''),id=getattr(r,'id',getattr(r,'event','')),start=str(r.start)[:13],銚子=dirn(c,r.start,r.end),東=round(-c.u[r.start:r.end].median(),1),南=round(c.v[r.start:r.end].median(),1),水戸=dirn(Z['水戸'],r.start,r.end),銚_館野=round((c['T']-tk['T'])[r.start:r.end].median(),1),館山_館野=round((Z['館山']['T']-tk['T'])[r.start:r.end].median(),1),勝浦_館野=round((Z['勝浦']['T']-tk['T'])[r.start:r.end].median(),1),熊谷上空=round(f.kum[r.start:r.end].median(),1),勝浦上空=round(f.katm[r.start:r.end].median(),1)) for r in q.itertuples()])
if __name__=='__main__':
    pd.options.display.width=250
    q=G['良47']; print(tab(q[share(S_,q)<.5]).to_string()); print(tab(G['違14']).to_string())
    q=G['CAD85']; q=q[share(S_,q)<.5]; x=tab(q); print('CAD85のうち南寄りでない',len(x)); print(x[['東','南','銚_館野','館山_館野','勝浦_館野','熊谷上空','勝浦上空']].describe().loc[['25%','50%','75%']])
