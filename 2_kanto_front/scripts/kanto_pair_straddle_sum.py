"""kanto_pair_straddle.py の出力のまとめ(300事例の線で測れる割合、飛ばす結び方の事例の数)。使い方: python3 kanto_pair_straddle_sum.py <data> <kanto_pair_straddle.py の出力>"""
import sys; DD, SF = sys.argv[1:3]; sys.argv=['x','','','','','D']
import pandas as pd,numpy as np, kanto_pair5_test as Q, kanto_profile_runs as PR
from kanto_profile_eval import truth,hit,events
D = DD; Q.f=PR.flags(D); Q.I=I=Q.f.index; Q.w=(Q.f.sea_cho|Q.f.sea_tat).values
R=pd.read_csv(SF,parse_dates=['t']); L=pd.read_csv(D+'/pair5_lines.csv.gz',parse_dates=['t']); L=L[L.k==0]; print('c1一致',len(L),len(R),np.nanmax(abs(np.sort(L.c1.dropna())-np.sort(R.c1.dropna()))))
X=pd.read_csv(D+'/event_exclusions.csv',parse_dates=['start','end']); X=X[X.event<=300]; O=pd.read_csv(D+'/pair5_reasons.csv').set_index('event')
rows=[R[(R.t>=e.start)&(R.t<=e.end)].assign(ev=e.event) for e in X.itertuples()]; Z=pd.concat(rows); Z['lost']=Z.ev.map(O.reason)!='keep'
for n,z in (('300事例の線',Z),('落ちる81',Z[Z.lost]),('残る219',Z[~Z.lost])):
    print(n,len(z)); 
    for W in (5,10): q=z[f'i{W}']; print(f'  幅{W}km 理想: 最大の組の割合 中央値{q.median():.2f} 10%{q.quantile(.1):.2f}; 全部測れる線{(q>.99).mean():.2f} 8割未満{(q<.8).mean():.2f} 半分以下{(q<=.5).mean():.2f}; 組ごとに全部測れる{z[f"full{W}"].mean():.2f}; 飛ばすと全部{(z[f"j{W}"]>.99).mean():.2f}')
    print('  はさむ組',z.pairs.median(),'両方5km超の組0の線',round((z.clean==0).mean(),2),'差 中央値 今',z.c1.median(),' 飛ばす3/5/7',z.s3.median(),z.s5.median(),z.s7.median(),' ずらし -25',z.cm.median(),z.cms.median(),' +25',z.cp.median(),z.cps.median(),' ≥5の割合 今',round((z.c1>=5).mean(),2),'5km',round((z.s5>=5).mean(),2),'ずらし今',round((pd.concat([z.cm,z.cp])>=5).mean(),2),'ずらし5km',round((pd.concat([z.cms,z.cps])>=5).mean(),2))
z=Z[Z.lost]; b=z[z.c1<5]; print('落ちる事例の5未満の時刻',len(b),' うち飛ばす5kmで5以上',round((b.s5>=5).mean(),2),' 理想10kmで全部測れない',round((b.i10<.99).mean(),2),' 5以上の時刻では',round((z[z.c1>=5].i10<.99).mean(),2))
TR=truth(D); J=pd.read_csv(f'{D}/events_275_judged.csv',parse_dates=['start','end']); l=J.label.fillna(''); good=J[J.excluded.isna()&l.str.contains('局地前線に見える|^局地前線\\(|^局地前線だけ|^CAD|暖域内の局地前線\\(|による局地前線|影響を受けた局地前線')]
G1=pd.read_csv(D+'/pair5_lines.csv.gz',parse_dates=['t']); G1=G1[G1.k==1]; ov=lambda E,q: np.array([bool(((q.start<=b)&(q.end>=a)).any()) for a,b in zip(E.start,E.end)],bool); o=[]
def row(n,r):
    E=Q.det(r); a=E[(E.start<='2014-02-08 18')&(E.end>='2014-02-08 06')]; s=lambda q:np.nan
    o.append(dict(条件=n,事例=len(E),残る300=int(ov(X,E).sum()),新しい=int((~ov(E,X)).sum()),確認済み44=hit(E,good),違う10=hit(E,TR['違う10']),日違う7=hit(E,TR['日:違う']),総観15=hit(E,TR['総観15']),CAD85=hit(E,TR['CAD85']),CADよい5=hit(E,TR['CADよい5']),荒木=len(a)))
row('今',G1); row('5℃ 今の結び方',R[R.c1>=5])
R['m3'],R['m5'],R['m7']=[R[['c1',k]].max(axis=1) for k in ('s3','s5','s7')]
for k,n in (('s3','飛ばす3km'),('s5','飛ばす5km'),('s7','飛ばす7km'),('m5','両方の大きいほう5km')): row(f'5℃ {n}',R[R[k]>=5])
row('5℃ 飛ばす5km 6',R[R.s5>=6]); row('4℃ 今の結び方',R[R.c1>=4])
pd.options.display.width=250; print(pd.DataFrame(o).to_string(index=False))
