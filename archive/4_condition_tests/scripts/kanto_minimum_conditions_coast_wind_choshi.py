"""館山か勝浦 >= a、または銚子(か水戸) >= b(事例の間の風速の中央値)の組み合わせ"""
import sys; sys.path[:0]=['.','/tmp/claude-0/s/873428040939/scratchpad/min']
from coast import *
pd.options.display.width=250; loose=dict(pct=30,L=30,w=1,kat=0,kum=0,s=2,e=2); base=dict(pct=20,L=50,w=2,kat=2,kum=1,s=1,e=1)
md=lambda q,c:np.array([W[c][a:b].median() for a,b in zip(q.start,q.end)])
O=[]
for a in (3,3.5,4,5,99):
    for c,b in (('銚子',99),('銚子',6),('銚子',7),('銚子',8),('水戸',3),('水戸',4)):
        if a==99 and b==99: continue
        ok=lambda q:(md(q,'館山か勝浦')>=a)|(md(q,c)>=b); O.append(dict(館山か勝浦=a,または=f'{c}>={b}' if b<99 else '-',**{k:f'{int(ok(q).sum())}/{len(q)}' for k,q in G.items()},**{n:int(ok(E).sum()) for n,E in (('全部緩める',run(**loose)),('20%50km緩める',run(**{**loose,'pct':20,'L':50})),('今',run(**base)))}))
print('条件1つだけで見て通る数'); print(pd.DataFrame(O).to_string(index=False))
q=G['良47'].copy(); q['館山']=md(q,'館山'); q['勝浦']=md(q,'勝浦'); q['銚子']=md(q,'銚子'); q['水戸']=md(q,'水戸'); print(q[md(q,'館山か勝浦')<4.5][['g','id','start','館山','勝浦','銚子','水戸']].round(1).to_string())
q=G['違14'].copy(); 
for c in ('館山','勝浦','銚子','水戸'): q[c]=md(q,c)
print(q[['g','id','start','館山','勝浦','銚子','水戸']].round(1).to_string())
k=G['今191']; x=k[md(k,'館山か勝浦')<4]; print('今の191で館山か勝浦<4',len(x)); print(x.assign(館山=md(x,'館山'),勝浦=md(x,'勝浦'),銚子=md(x,'銚子'))[['event','start','hours','label','cad','館山','勝浦','銚子']].to_string())
u=W[['館山','勝浦','銚子','水戸','つくば（館野）']]; print('冬の全時刻の風速 中央値・上位25%',u.median().round(1).to_dict(),u.quantile(.75).round(1).to_dict())
