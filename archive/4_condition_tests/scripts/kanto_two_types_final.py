import sys; sys.path[:0]=['.','/tmp/claude-0/s/873428040939/scratchpad/min']
from twotype import *
W=pd.read_pickle(SP+'/min/warmwind.pkl'); O=[]; pd.options.display.width=250
E1=lambda x:x[(x.de>=2)&(x.nx>x.ny.abs())]; S1=lambda x:x[(x.dv>=2)&(x.wv>=0)]
def typed(qs,qe,n,b=3):
    a,c=fin(kg&at(qs)&ge(f.katm,2),qs,f.sea_s),fin(kg&at(qe)&(f.sea_e>=b),qe); E=union(a,c); O.append(dict(条件=n,事例=len(E),南=len(a),東=len(c),両方=int((E.ty.str.len()>1).sum()),**{x:hit(E,y) for x,y in G.items()})); return a,c,E
a,c,E=typed(S1(W),E1(W),'案(銚子3)'); typed(S1(W),E1(W),'銚子4',4); typed(S1(W),E1(W),'銚子5',5)
typed(W[W.dv>=2],E1(W),'南の型の暖気側の風を問わない'); typed(S1(W),W[(W.de>=2)&(W.nx>0)],'東の型 nx>0 だけ')
print(pd.DataFrame(O).to_string(index=False)); print('型別の一致'); print(pd.DataFrame([dict(型=n,**{x:f'{hit(e,y)}/{len(y)}' for x,y in G.items()}) for n,e in (('南',a),('東',c))]).to_string(index=False))
l=[r for r in Kp.itertuples() if not ov(E,r.start,r.end).any()]; print('216でなくなる',len(l),[(int(r.event),(r.label[:12] if isinstance(r.label,str) else '')+('CAD' if r.cad else '')) for r in l]); print('新しい',[(str(x)[:13],t) for x,y,t in zip(E.start,E.end,E.ty) if not ov(X,x,y).any()])
print('違14',[(r.g,r.id) for r in G['違14'].itertuples() if hit(E,G['違14'].loc[[r.Index]])],'1079',ov(E,pd.Timestamp('2024-02-05 12'),pd.Timestamp('2024-02-06')).any()); d=((E.end-E.start)/pd.Timedelta('1h')+1); print('期間の中央値',d.median(),'前',Kp.hours.median()); print('両方の型',[(str(x)[:13],str(y)[:13]) for x,y,t in zip(E.start,E.end,E.ty) if len(t)>1])
E.to_pickle(SP+'/min/typed.pkl')
