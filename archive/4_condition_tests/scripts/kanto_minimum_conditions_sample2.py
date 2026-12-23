"""loose_sample.csv を、館山か勝浦の風速(事例の間の中央値)3 m/s 以上の事例だけに入れ替える。残る番号はそのまま、足りない分は同じグループから無作為に補う(番号1113〜)"""
import sys; sys.path[:0]=['.','/tmp/claude-0/s/873428040939/scratchpad/min']
from coast import *
base=dict(pct=20,L=50,w=2,kat=2,kum=1,s=1,e=1); loose=dict(pct=30,L=30,w=1,kat=0,kum=0,s=2,e=2); h6=pd.Timedelta('6h'); rd=lambda f:pd.read_csv(D+f,parse_dates=['start','end'])
P,J,Y,S=rd('/trial/profile_events.csv'),rd('/events_226_judged.csv'),rd('/event_numbers.csv'),rd('/trial/loose_sample.csv'); known=pd.concat([q[['start','end']] for q in (P,J[J.label.notna()|J.excluded.notna()],Y)])
near=lambda q,a,b:((q.start<=b+h6)&(q.end>=a-h6)).any(); c3=lambda E:np.array([W['館山か勝浦'][a:b].median()>=3 for a,b in zip(E.start,E.end)],bool)
gr={'風の形':dict(kat=0,kum=0,s=2,e=2),'傾度と長さ':dict(pct=30,L=30),'風の差':dict(w=1)}; fr=[]; Ls={}; print('今',int(c3(run(**base)).sum()))
for k,v in gr.items(): E=run(**{**base,**v}); fr.append(E); print(k,'全部',len(E),'沿岸3以上',int(c3(E).sum())); Ls[k]=E[[not near(known,a,b) for a,b in zip(E.start,E.end)]]
E=run(**loose); q=pd.concat([known]+fr); Ls['2つ以上']=E[[not near(q,a,b) for a,b in zip(E.start,E.end)]]
for k in ('pct','L','w','kat','kum','s','e'): E=run(**{**base,k:loose[k]}); print(k,'だけ',len(E),'→',int(c3(E).sum()))
S['keep']=c3(S); rng=np.random.default_rng(3); o=S[S.keep].drop(columns='keep'); print('残る',o.id.tolist(),'外れる',S.id[~S.keep].tolist()); n=max(S.id)+1; new=[]
for k,E in Ls.items():
    C_=E[c3(E)]; print(k,'増えた',len(E),'沿岸3以上',len(C_)); need=3-(o.group==k).sum(); al=pd.concat([S,o])
    for i in rng.permutation(len(C_)):
        if need<=0: break
        r=C_.iloc[i]
        if near(al,r.start,r.end): continue
        new.append((k,r.start,r.end)); al=pd.concat([al,pd.DataFrame([dict(start=r.start,end=r.end)])]); need-=1
new=[new[i] for i in rng.permutation(len(new))]; o=pd.concat([o,pd.DataFrame([dict(id=n+i,group=g,start=a,end=b) for i,(g,a,b) in enumerate(new)])]); o.to_csv(D+'/trial/loose_sample.csv',index=False); print(o.id.tolist())
