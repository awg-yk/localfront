"""銚子と館山の海からの風のしきい値を、同じ 5 m/s にしてよいかの確かめ(2026-12-25、ユーザーの質問。平均風速は銚子のほうが大きい)。
1. 風の強さを、全時刻・海からの風の時刻・沖(大島)で南寄りの風が強いときで比べる(銚子の移設 2023-12-06 より前)。2. しきい値を地点ごとに変えて事例を作り直し、数・確認済みの前線・地図の相関を比べる。
使い方: python3 kanto_station_threshold.py <hourly.pkl> <data>"""
import sys,pickle
import numpy as np,pandas as pd,kanto_profile_runs as PR,kanto_profile_events as PE
from kanto_profile_eval import events,truth,hit
D=sys.argv[2]; P=pd.read_csv(f'{D}/profile_hourly.csv.gz',index_col=0,parse_dates=True); f=PR.flags_of(P); A=pickle.load(open(sys.argv[1],'rb')); g=lambda n:A[n][~A[n].index.duplicated()].ws
print('通年平均 2010-2022', {n:round(g(n)['2010':'2022'].mean(),2) for n in('銚子','館山','勝浦','大島','三宅島')}); print('11-3月',{n:round(g(n).reindex(P.index)[:'2023-11-30'].mean(),2) for n in('銚子','館山')})
pre=P.index<'2023-12-06'; W={}
PR.SEA=0.3
for k in('cho','tat'): W[k]=PR.sea_wind(P,k).values
for k,n in(('cho','銚子'),('tat','館山')):
    x=P[f'{k}_ws'][W[k]&pre]; print(n,'海からの風の時刻',len(x),f'全時刻の{len(x)/pre.sum():.0%}','平均',round(x.mean(),2),'中央値',x.median(),'5以上の割合',round((x>=5).mean(),2),'全時刻に占める5以上',round((x>=5).sum()/pre.sum(),3))
xc=P.cho_ws[W['cho']&pre]; xt=P.tat_ws[W['tat']&pre]; p=(xc>=5).mean(); print('銚子5と同じ割合(海からの風の中で)になる館山',round(xt.quantile(1-p),1),' 館山5と同じになる銚子',round(xc.quantile(1-(xt>=5).mean()),1))
o=P.index; both=W['cho']&W['tat']&pre; print('両方とも海からの風',both.sum(),'銚子平均',P.cho_ws[both].mean().round(2),'館山平均',P.tat_ws[both].mean().round(2))
os_=A['大島'][~A['大島'].index.duplicated()].reindex(o); s=(os_.wd.between(150,250)&(os_.ws>=5)).values&pre; print('大島で南寄り5以上のとき 銚子',P.cho_ws[s].median(),'館山',P.tat_ws[s].median(),'n',s.sum())
for lab,m in(('南寄り(南東〜南西)',(135,225)),): 
    for k,n in(('cho','銚子'),('tat','館山')): w=np.degrees(np.arctan2(-P[f'{k}_u'],-P[f'{k}_v']))%360; q=(w>=m[0]-5)&(w<=m[1]+5)&pre&(P[f'{k}_ws']>0); print(lab,n,'n',q.sum(),'平均',P[f'{k}_ws'][q].mean().round(2),'5以上',round((P[f'{k}_ws'][q]>=5).mean(),2))
R=pd.read_csv(f'{D}/profile_runs.csv.gz',parse_dates=['t']).iloc[PE.front_lines(D)[3]]; ln=np.asarray(f.index.isin(R.t)); X=pd.read_csv(f'{D}/event_exclusions.csv',parse_dates=['start','end']); Y=X[X.excluded.isna()]; T=truth(D); ov=lambda a,b:np.array([((b.start<=r.end)&(b.end>=r.start)).any() for r in a.itertuples()]); l=Y.label.fillna(''); good=Y[l.str.contains('局地前線|CAD')&~l.str.contains('ではない|難しい')]; bad=X[X.excluded.notna()]
by=[('銚子だけ' if not f.sea_tat[r.start:r.end].any() else '館山だけ' if not f.sea_cho[r.start:r.end].any() else '両方') for r in Y.itertuples()]; print('300事例の風',pd.Series(by).value_counts().to_dict())
import kanto_grid as K
tl,off,cells,sel=PE.front_lines(D); fm=lambda E:sum(np.bincount(np.unique(np.concatenate([cells[off[q]:off[q+1]] for q in sel[(tl>=a.value)&(tl<=b.value)]])),minlength=K.GX.size) for a,b in zip(E.start,E.end)); B=fm(Y); ms=B>0
def on(k,s): PR.SEA=s; return PR.sea_wind(P,k).values
rows=[]
for c,t in((5,5),(5,4.5),(5,4),(5,3.7),(5,3),(6,5),(6.5,5),(7,5),(6,4),(4,5)):
    E=events((on('cho',c)|on('tat',t))&ln,f.index,PE.DUR); E=E[(PE.cold_types(D,f,E).ctype!=2).values].reset_index(drop=True); n=E[~ov(E,Y)]; rows.append(dict(銚子=c,館山=t,事例=len(E),今の300が残る=ov(Y,E).sum(),新しい=len(n),地図の相関=round(np.corrcoef(fm(E)[ms],B[ms])[0,1],3),外した16に重なる=ov(bad,E).sum(),確認済み=f'{ov(good,E).sum()}/{len(good)}',**{k:hit(E,T[k]) for k in('違う10','総観15','日:前線','日:違う','CAD85')}))
print(pd.DataFrame(rows).to_string(index=False))
