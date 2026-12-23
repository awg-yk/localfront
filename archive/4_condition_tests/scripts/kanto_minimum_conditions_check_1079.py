import sys; sys.path[:0]=['.','/tmp/claude-0/s/873428040939/scratchpad/min']
from final import *
loose=dict(pct=30,L=30,w=1,kat=0,kum=0,s=2,e=2); L=R[(R.pct==30)&(R.len>=30)&((R.dv>=1)|(R.de>=1))].groupby('t')[['len','dv','de']].max()
d1=lambda s,t:dirn(s,t,t)
for t in pd.date_range('2024-02-05 06:00','2024-02-06 12:00',freq='h'):
    print(f'{t:%d %H}','*' if pd.Timestamp('2024-02-05 11')<=t<=pd.Timestamp('2024-02-05 18') else ' ','銚子',d1(c,t),f'{c["T"][t]:.1f}℃ 東{E_[t]:.1f} 南{c.v[t]:.1f}','館山',d1(Z['館山'],t),f'{Z["館山"]["T"][t]:.1f}','勝浦',d1(Z['勝浦'],t),f'{Z["勝浦"]["T"][t]:.1f}','水戸',d1(Z['水戸'],t),'館野',f'{tk["T"][t]:.1f}','上空 勝',round(f.katm[t],1),'熊',round(f.kum[t],1),'線',L.loc[t].round(1).tolist() if t in L.index else '-')
E=run(**loose); print(E[(E.start<'2024-02-07')&(E.end>'2024-02-04')])
x=G['CAD85'].copy(); Es=run(**loose); fx=C_['または 銚子の東風成分>=5']
# 判定の仕方の違い: 半分以上の時刻 / 続けて n 時間
from kanto_grid_cells import event_spans
def runmax(c_,a,b):
    v=c_[a:b].values; m=n=0
    for k_ in v: n=n+1 if k_ else 0; m=max(m,n)
    return m
def tot(c_,a,b): return int(c_[a:b].sum())
print('方法ごとの通る数'); 
for n,g_ in (('半分以上',lambda c_,a,b:c_[a:b].mean()>=.5),('続けて3時間以上',lambda c_,a,b:runmax(c_,a,b)>=3),('続けて4時間以上',lambda c_,a,b:runmax(c_,a,b)>=4),('続けて6時間以上',lambda c_,a,b:runmax(c_,a,b)>=6),('3分の1以上',lambda c_,a,b:c_[a:b].mean()>=1/3)):
    for m_,cc in (('東>=5',fx),('東>=5(東>=北は問わず 風速>=7で北東〜南東)',S_|((c.ws>=7)&(E_>=.7*c.ws)))): print(n,m_,{k_:f'{sum(bool(g_(cc,a,b)) for a,b in zip(q.start,q.end))}/{len(q)}' for k_,q in G.items()},'緩',sum(bool(g_(cc,a,b)) for a,b in zip(Es.start,Es.end)))
