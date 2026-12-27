"""気温差 5 ℃(定義)は変えずに、定義に書かれていない条件(5 ℃ が続く時間・途切れ・上位20%)を変えたときの事例の数(試し、2026-12-27、ユーザーの質問)。検出の条件は変えていない。線の表は pair5_lines.csv.gz(kanto_pair5_test.py)
使い方: python3 kanto_pair5_free.py <data>"""
import sys; sys.path.insert(0,'.'); D_=sys.argv[1]; sys.argv=['x','','','','','D']
import pandas as pd,numpy as np, kanto_pair5_test as Q, kanto_profile_runs as PR, kanto_profile_events as PE
from kanto_profile_eval import truth,hit
D=D_; f=PR.flags(D); I=f.index; sp=np.fmax(f.get('cho_ws',np.nan),0) if 'cho_ws' in f else None
R=pd.read_csv(D+'/pair5_lines.csv.gz',parse_dates=['t']); G0=R[(R.k==0)&(R.c1>=5)]; G1=R[R.k==1]; w=(f.sea_cho|f.sea_tat).values
def ev(on,gap,dur):
    t=np.flatnonzero(on); s=np.split(t,np.flatnonzero(np.diff(t)>gap+1)+1); E=pd.DataFrame([(I[a[0]],I[a[-1]]) for a in s if len(a)],columns=['start','end']); k=(E.end-E.start)/pd.Timedelta('1h')+1>=dur; return E[k].reset_index(drop=True)
def syn(E,R):
    q=R.sort_values('len').groupby('t')[['dv','de']].last().reindex(I); g=(f.dep>=PE.COLD_H).astype(float).where(f.dep.notna()); k=[not (g[a:b].mean()>=PE.COLD_SHARE and not q.de[a:b].median()>q.dv[a:b].median() and f.turn[a:b].mean()<=-PE.TURN) for a,b in zip(E.start,E.end)]; return E[np.array(k,bool)].reset_index(drop=True)
X=pd.read_csv(D+'/event_exclusions.csv',parse_dates=['start','end']); X=X[X.event<=300]; TR=truth(D); ov=lambda E,q: np.array([bool(((q.start<=b)&(q.end>=a)).any()) for a,b in zip(E.start,E.end)],bool); J=pd.read_csv(f'{D}/events_275_judged.csv',parse_dates=['start','end']); l=J.label.fillna(''); good=J[J.excluded.isna()&l.str.contains('局地前線に見える|^局地前線\\(|^局地前線だけ|^CAD|暖域内の局地前線\\(|による局地前線|影響を受けた局地前線')]
o=[]
def row(n,E): o.append(dict(条件=n,事例=len(E),残る300=int(ov(X,E).sum()),新しい=int((~ov(E,X)).sum()),確認済み44=hit(E,good),違う10=hit(E,TR['違う10']),CAD85=hit(E,TR['CAD85']),CADよい5=hit(E,TR['CADよい5']),No90=bool(ov(X[X.event==90],E)[0])))
on=w&I.isin(G0.t); on1=w&I.isin(G1.t); B=syn(ev(on1,1,6),G1); row('今',B)
for g,d in ((1,6),(2,6),(3,6),(1,5),(1,4),(1,3)): row(f'毎時5℃ 途切れ{g}h {d}h',syn(ev(on,g,d),G0))
c=G0.groupby('t').c1.max().reindex(I); n5=np.array([(c[a:b]>=5).sum() for a,b in zip(B.start,B.end)]); h=((B.end-B.start)/pd.Timedelta('1h')+1).values
for n,k in (('1時間以上',n5>=1),('2時間以上',n5>=2),('3時間以上',n5>=3),('半分以上',n5>=h/2)): row(f'今の事例のうち5℃が{n}',B[k])
Ga=R[R.k==0]; C=syn(ev(w&I.isin(Ga.t),1,6),Ga); row('上位20%なし(5℃も問わない)',C); m=np.array([(c[a:b]>=5).sum() for a,b in zip(C.start,C.end)]); hc=((C.end-C.start)/pd.Timedelta('1h')+1).values
for n,k in (('1時間以上',m>=1),('2時間以上',m>=2),('3時間以上',m>=3),('半分以上',m>=hc/2)): row(f'上位20%なし 6時間のうち5℃が{n}',C[k])
pd.options.display.width=250; print(pd.DataFrame(o).to_string(index=False)); print([c for c in f.columns])
