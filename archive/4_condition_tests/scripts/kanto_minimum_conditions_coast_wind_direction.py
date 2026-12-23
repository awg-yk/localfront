"""館山・勝浦の風速 3 m/s 以上に、風向(北寄りでない)を加える試し。毎時に判定し、事例の半分以上の時刻で満たすかを見る"""
import sys,pickle; sys.path[:0]=['.','/tmp/claude-0/s/873428040939/scratchpad/min']
from combo import *
A=pickle.load(open(SP+'/hourly.pkl','rb')); Q={}
for s in ('館山','勝浦'):
    a=A[s][~A[s].index.duplicated()].reindex(f.index); r=np.radians(a.wd); Q[s]=pd.DataFrame(dict(ws=a.ws,v=np.where(a.ws==0,0,-a.ws*np.cos(r)),u=np.where(a.ws==0,0,-a.ws*np.sin(r))),index=f.index).where(a.ws.notna())
del A; t,k=Q['館山'],Q['勝浦']; WS=np.fmax(t.ws,k.ws); st=lambda s,c:((s.ws>=3)&(s.v>=c))
strong=pd.DataFrame(dict(t=t.v,k=k.v)).where(pd.DataFrame(dict(t=t.ws>=k.ws.fillna(-1),k=k.ws>t.ws.fillna(-1)))).sum(axis=1,min_count=1)   # 強い方の地点の南風成分
F_={'風速だけ(強い方>=3)':WS>=3,'どちらかが 3以上で北寄りでない(v>=0)':st(t,0)|st(k,0),'どちらかが 3以上でやや南寄り(v>=1)':st(t,1)|st(k,1),'強い方が 3以上で北寄りでない':(WS>=3)&(strong>=0),'上+どちらも北寄りでない(v>-1)':(st(t,0)|st(k,0))&~(t.v<=-1)&~(k.v<=-1),'館山だけ 3以上で v>=0':st(t,0),'勝浦だけ 3以上で v>=0':st(k,0)}
share=lambda c,q:np.array([c[a:b].mean() for a,b in zip(q.start,q.end)])
if __name__=='__main__':
    pd.options.display.width=250; base=dict(pct=20,L=50,w=2,kat=2,kum=1,s=1,e=1); loose=dict(pct=30,L=30,w=1,kat=0,kum=0,s=2,e=2); Eb,El=run(**base),run(**loose); O=[]
    for n,c in F_.items():
        for h in (.5,):
            e=El[share(c,El)>=h]; O.append(dict(条件=n,**{g:f'{int((share(c,q)>=h).sum())}/{len(q)}' for g,q in G.items()},今=int((share(c,Eb)>=h).sum()),緩める=len(e),**{'緩めた後 '+g:hit(e,G[g]) for g in ('良47','総26','違14','CAD85')}))
    print(pd.DataFrame(O).to_string(index=False))
    N='北 北北東 北東 東北東 東 東南東 南東 南南東 南 南南西 南西 西南西 西 西北西 北西 北北西'.split(); d=lambda s,a,b:(lambda x:f"{N[int(round((np.degrees(np.arctan2(-x.u.mean(),-x.v.mean()))%360)/22.5))%16]}{x.ws.median():.0f}")(s[a:b])
    c=F_['どちらかが 3以上で北寄りでない(v>=0)']
    for g in ('良47','違14'):
        q=G[g]; s=share(c,q); q=q[(s<.5) if g=='良47' else s==s]; print(g,[(r.g,r.id,str(r.start)[:10],'館山',d(t,r.start,r.end),'勝浦',d(k,r.start,r.end),round(float(share(c,q.loc[[r.Index]])[0]),2)) for r in q.itertuples()])
    q=G['今191']; s=share(c,q); print('今191で落ちる',[(r.event,'CAD' if r.cad else '','館山'+d(t,r.start,r.end),'勝浦'+d(k,r.start,r.end)) for r in q[s<.5].itertuples()])
    S=pd.read_csv(D+'/trial/loose_sample.csv',parse_dates=['start','end']); print('試しの12', dict(zip(S.id,(share(c,S)).round(2))))
