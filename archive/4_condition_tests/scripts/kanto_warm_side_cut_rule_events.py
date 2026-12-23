import sys; sys.path[:0]=['.','/tmp/claude-0/s/873428040939/scratchpad/min']
import warm2; from warm2 import *
Q=pd.read_pickle(SP+'/min/trimc.pkl'); O=[]; Es={}
for h in (-1,1,2,3):
    warm2.W=Q[Q.h==h]; E=run(np.ones(len(warm2.W),bool)); Es[h]=E; O.append(dict(窓=h,線=len(warm2.W),事例=len(E),のべ時間=int(((E.end-E.start)/pd.Timedelta('1h')+1).sum()),**{a:hit(E,b) for a,b in G.items()}))
print(pd.DataFrame(O).to_string(index=False)); b=Es[-1]
for h in (1,2,3):
    E=Es[h]; print(h,'なくなる',[(r.event,r.label if isinstance(r.label,str) else '') for r in Kp.itertuples() if ov(b,r.start,r.end).any() and not ov(E,r.start,r.end).any()],'新しい',[str(a)[:13] for a,c in zip(E.start,E.end) if not ov(b,a,c).any()])
a=Q[Q.h==-1]; c=Q[Q.h==3]; ta=set(a.t); print('線のある時刻',len(ta),'→',c.t.nunique(),' 線の長さの合計が変わる時刻',int((a.groupby('t').len.sum().sub(c.groupby('t').len.sum(),fill_value=0).abs()>1).sum()))

for h in (1,2,3):
    c=Q[Q.h==h]; z=lambda q:sum(len(q[(q.t>=a)&(q.t<=b_)&(q.lon<140.3)&q.lat.between(35.2,35.85)]) for a,b_ in zip(AD.start,AD.end)); print('加34の東京湾付近の線',z(Q[Q.h==-1]),'→',z(c))
