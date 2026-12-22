"""上下の風の形(①勝浦上空の南風 ②熊谷地上に南風がない ③熊谷上空の南風)+ 緩めた温度傾度の、しきい値の強さを変えた答え合わせ。使い方(2_kanto_front/scripts から): python3 check_profile_thresholds.py ../data/profile_runs.csv.gz <作業用フォルダ>"""
# 候補の条件の強さを動かしたときの答え合わせ(上空の欠測は「不明」としてアメダスの条件だけで通す)
import sys; sys.path.insert(0,'.')
import numpy as np,pandas as pd
from kanto_profile_eval import truth,hit,events
from kanto_profile_runs import flags
D='../data'; T=truth(D); f=flags(D); R=pd.read_csv(sys.argv[1],parse_dates=['t']); R=R[(R.len>=50)&((R.dv>=2)|(R.de>=2))]
X=pd.read_csv(D+'/event_exclusions.csv',parse_dates=['start','end']); T['今の226']=X; T['南風なしで外した21']=X[X.excluded=='上空に南風なし']; T['総観残り']=X[X.excluded=='総観規模の前線']; o=[]
def go(nm,pct,a,b,c,dur,miss=True,kc='kat',strongpct=None):
    ok=lambda s,th: (s>=th)|(s.isna() if miss else False)
    r=R[R.pct==pct]; pc=ok(f[kc],a)&ok(f.kum,b)&~(f.sfc>=c); on=pc.values&np.asarray(f.index.isin(r.t)); E=events(on,f.index,dur)
    both=f.kat.isna()&f.kum.isna(); E['miss']=[both[x:y].mean() for x,y in zip(E.start,E.end)]; E['new']=[not bool(((X.start<=y)&(X.end>=x)).any()) for x,y in zip(E.start,E.end)]
    o.append(dict(条件=nm,事例=len(E),新しい=int(E.new.sum()),上空なし=int((E.miss>.5).sum()),**{k:hit(E,v) for k,v in T.items()})); return E
for p in (10,20,30): go(f'上位{p}% ①3 ②1 ③1',p,3,1,1,6)
E=go('  上位20% 欠測は外す',20,3,1,1,6,False)
for a in (2,4,5): go(f'上位20% ①{a} ②1 ③1',20,a,1,1,6)
for c in (0,.5,2): go(f'上位20% ①3 ②{c} ③1',20,3,1,c,6)
for b in (0,2,3): go(f'上位20% ①3 ②1 ③{b}',20,3,b,1,6)
for d in (4,5,8): go(f'上位20% ①3 ②1 ③1 {d}h',20,3,1,1,d)
pd.set_option('display.width',300); pd.set_option('display.unicode.east_asian_width',True); print(pd.DataFrame(o).to_string(index=False))
E=go('x',20,3,1,1,6); E.to_csv(sys.argv[2]+'/candA.csv',index=False); n=E[E.new]; print('新しい事例 月',n.start.dt.month.value_counts().to_dict(),'長さ中央',((n.end-n.start)/pd.Timedelta('1h')+1).median(),'冬ごと',n.groupby((n.start+pd.Timedelta('90d')).dt.year).size().to_dict())
lost=[(x.event,str(x.start)[:13],round(f.kat[x.start:x.end].median(),1),round(f.kum[x.start:x.end].median(),1),round(f.sfc[x.start:x.end].median(),1)) for x in X[X.excluded.isna()].itertuples() if not ((E.start<=x.end)&(E.end>=x.start)).any()]; print('今の180で落ちる',len(lost),lost)
