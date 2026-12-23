import sys; sys.path[:0]=['.','/tmp/claude-0/s/873428040939/scratchpad/min']
from east import *
pd.options.display.width=250; base=dict(pct=20,L=50,w=2,kat=2,kum=1,s=1,e=1); loose=dict(pct=30,L=30,w=1,kat=0,kum=0,s=2,e=2); q=G['CAD85']; q79=q[q.id==78]; print(q79[['id','start','end']].values.tolist()); O=[]
for n,p in (('今',base),('緩める',loose)):
    for b in (5,4,3):
        E=run2(**p,coast=S_|(E_>=b),free=b); x=E[(E.start<='2024-02-06')&(E.end>='2024-02-05')]; O.append(dict(条件=n,銚子の東=b,事例=len(E),**{k_:hit(E,v) for k_,v in G.items()},**{'1079':hit(E,q79)},期間=[f'{a:%d %H}-{z:%d %H}' for a,z in zip(x.start,x.end)]))
print(pd.DataFrame(O).to_string(index=False))
E=run2(**loose,coast=C_['または 銚子の東風成分>=5'],free=5); g=G['良47']; print('緩める+免除で落ちる良い事例',[(r.g,r.id,str(r.start)[:10]) for r in g.itertuples() if not hit(E,g.loc[[r.Index]])])
r=R0[(R0.t>='2024-02-05 12')&(R0.t<='2024-02-05 22')]; okl=lambda p,L,w:r[(r.pct==p)&(r.len>=L)&((r.dv>=w)|(r.de>=w))].t.dt.hour.unique().tolist(); print('線のある時刻 今',okl(20,50,2),'緩',okl(30,30,1))
