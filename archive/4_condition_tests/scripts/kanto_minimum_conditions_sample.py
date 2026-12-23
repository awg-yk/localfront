"""最低条件の試し(2026-12-23)。kanto_minimum_conditions_{limits,lines,combos,sample}.py の順に使う(もとの名前は crit・ext・combo・pick)。"""
import sys; sys.path[:0]=['.','/tmp/claude-0/s/873428040939/scratchpad/min']
from combo import *
base=dict(pct=20,L=50,w=2,kat=2,kum=1,s=1,e=1); P=pd.read_csv(D+'/trial/profile_events.csv',parse_dates=['start','end']); J=pd.read_csv(D+'/events_226_judged.csv',parse_dates=['start','end']); Y=pd.read_csv(D+'/event_numbers.csv',parse_dates=['start','end']); h6=pd.Timedelta('6h')
known=pd.concat([P[['start','end']],J.loc[J.label.notna()|J.excluded.notna(),['start','end']],Y[['start','end']]]); ov=lambda q,a,b,h=h6*0:((q.start<=b+h)&(q.end>=a-h)).any()
gr={'風の形':dict(kat=0,kum=0,s=2,e=2),'傾度と長さ':dict(pct=30,L=30),'風の差':dict(w=1)}; Ls={}; fr=[]
for k,v in gr.items(): E=run(**{**base,**v}); fr.append(E); Ls[k]=E[[not ov(known,a,b,h6) for a,b in zip(E.start,E.end)]]
E=run(pct=30,L=30,w=1,kat=0,kum=0,s=2,e=2); q=pd.concat([known]+fr); Ls['2つ以上']=E[[not ov(q,a,b,h6) for a,b in zip(E.start,E.end)]]
rng=np.random.default_rng(20261223); o=[]
for k,E in Ls.items():
    print(k,'増えた',len(E),'長さ(時間)中央',((E.end-E.start)/pd.Timedelta('1h')+1).median(), '時間帯(開始)昼6-17時',int(E.start.dt.hour.between(6,17).sum()))
    n=0
    for i in rng.permutation(len(E)):
        r=E.iloc[i]
        if any(r.start<=b+h6 and r.end>=a-h6 for _,a,b in o): continue
        o.append((k,r.start,r.end)); n+=1
        if n==3: break
o=[o[i] for i in rng.permutation(len(o))]; S=pd.DataFrame(o,columns=['group','start','end']); S.insert(0,'id',range(1101,1101+len(S))); S.to_csv(D+'/trial/loose_sample.csv',index=False); print(S.to_string())
