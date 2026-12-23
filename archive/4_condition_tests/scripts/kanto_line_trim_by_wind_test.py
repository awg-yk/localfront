"""kanto_line_contour_distance.py の出力(linedist.csv.gz)から、線を「暖気側の風が1.5 m/s以上の部分だけ」に切ったときに残る事例を数える(試し。採用していない)。2_kanto_front/scripts で実行する。"""
import sys; sys.path.insert(0,'.')
import pandas as pd,numpy as np
from kanto_grid_cells import event_spans
from kanto_profile_eval import truth,hit
R=pd.read_csv('linedist.csv.gz',parse_dates=['t']); X=pd.read_csv('../data/trial/event_exclusions.csv',parse_dates=['start','end']); X=X[X.excluded.isna()].reset_index(drop=True); T=truth('../data')
R['ok']=(R.zw>=1.5)|R.zw.isna()
R['seg']=(R.ok!=R.groupby(['t','i']).ok.shift()).cumsum(); g=R[R.ok].groupby(['t','i','seg']); n=g.d.transform('size')
for m in (50,40,30):
    k=R[R.ok].copy(); k['L']=n*5; k=k[k.L>=m]; keep=[]
    for a,b in zip(X.start,X.end):
        h=pd.date_range(a,b,freq='h'); s=False
        for ty in '南東': s|=len(event_spans(pd.Series(h.isin(k[k.ty==ty].t),index=h),min_h=6))>0
        keep.append(s)
    Y=X[keep]; D=X[~np.array(keep)]
    print(m,'km 残る',len(Y),'/232  判定',{q:f'{hit(X,T[q])}→{hit(Y,T[q])}' for q in ('局地20','違う10','総観15','CADよい5','CAD85')}, '確認済みで外れる',D[D.label.notna()][['event','label']].values.tolist(),'点の5km以内',(k.d<=5).mean().round(2),'15km超',(~(k.d<=15)).mean().round(3))
