import sys; sys.path[:0]=['.','/tmp/claude-0/s/873428040939/scratchpad/min']
from twotype import *
P=pd.read_csv(D+'/profile_hourly.csv.gz',index_col=0,parse_dates=True); q=L['切る']; mx=q.groupby('t')[['dv','de']].max().reindex(f.index)
for no in (77,249):
    r=Kp[Kp.event==no].iloc[0]; print(no,r.start,r.end,r.label); a,b=r.start-pd.Timedelta('2h'),r.end+pd.Timedelta('2h')
    print(pd.DataFrame(dict(dv=mx.dv[a:b].round(1),de=mx.de[a:b].round(1),勝浦上空=f.katm[a:b].round(1),銚子東=f.sea_e[a:b].round(1),館山=P.tat_ws[a:b],館山南=P.tat_v[a:b].round(1),勝浦南=P.ktu_v[a:b].round(1),南型=(kg&at(q[q.dv>=2])&ge(f.katm,2))[a:b].astype(int),東型=(kg&at(q[q.de>=2])&(f.sea_e>=3))[a:b].astype(int))).to_string())
W=pd.read_pickle(SP+'/min/warmwind.pkl'); W['tb']=(W.ny.abs()>W.nx.abs())&W.lat.between(35.2,35.85)&(W.lon<140.3)&(W.wv<0); print('東京湾付近の東西・暖気側が北寄りの線(時刻が条件を満たすもの)')
base=kg&~out
for n,h,l in (('今',base&(ge(f.katm,2)|(f.sea_e>=3)),W),('南の型 dv>=2',base&ge(f.katm,2),W[W.dv>=2]),('東の型 de>=2',base&(f.sea_e>=3),W[W.de>=2]),('東の型で暖気側が東(nx>|ny|)',base&(f.sea_e>=3),W[(W.de>=2)&(W.nx>W.ny.abs())])): x=l[l.t.isin(f.index[h])]; print(n,'線',len(x),'東京湾の不適当',int(x.tb.sum()))
# 型ごとに: 東の型は暖気側が東の線だけ(切らない)
O=[]; pd.options.display.width=250
def typed(qs,qe,n):
    S=kg&at(qs)&ge(f.katm,2); Ea=kg&at(qe)&(f.sea_e>=3); E=union(fin(S,qs,f.sea_s),fin(Ea,qe)); O.append(dict(条件=n,事例=len(E),**{a:hit(E,b) for a,b in G.items()})); return E
c=L['切る']; e1=typed(c[c.dv>=2],c[c.de>=2],'切る'); e2=typed(W[W.dv>=2],W[(W.de>=2)&(W.nx>W.ny.abs())],'切らず、東の型は暖気側が東の線だけ'); e3=typed(W[(W.dv>=2)&(-W.ny>W.nx.abs())],W[(W.de>=2)&(W.nx>W.ny.abs())],'さらに南の型は暖気側が南の線だけ'); e4=typed(W[(W.dv>=2)&(W.wv>=0)],W[(W.de>=2)&(W.wu<=0)&(W.nx>W.ny.abs())],'e2+南の型は暖気側が南寄りの風')
print(pd.DataFrame(O).to_string(index=False))
