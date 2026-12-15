"""ウィンドプロファイラ(熊谷・水戸)で、冷たい側の「北風の層の上端」を求め、総観規模の寒気に覆われた時刻を見分ける試み。

北風の層の上端: 地上(アメダスの風、静穏は0とみなす)から上へ、南北の風 v が 0 以下(北風か0)の高さが続く一番上の高さ。
  地上だけ北風で 291 m が南風なら 0 m。291〜2620 m がすべて北風なら 9999(2.6 km 以上)。
出力: 明瞭な前線の事例(前後3時間)の毎時の値と、冬(11〜3月、2020〜2025年)の全時刻の分布。
"""
import sys, pandas as pd, numpy as np, pickle
P=pd.read_pickle(sys.argv[1])
A=pickle.load(open(sys.argv[2],'rb'))
HS=[291, 582, 873, 1164, 1455, 1747, 2038, 2329, 2620]
def prof(t,st):
    try: return P.loc[(t,st)].v.reindex(HS)
    except KeyError: return None
def sfc_v(t,n):
    a=A[n]; ws=a.ws.get(t,np.nan); wd=a.wd.get(t,np.nan)
    return 0.0 if ws==0 else -ws*np.cos(np.radians(wd))
def ndepth(t,st,stn):
    x=prof(t,st)
    if x is None or x.notna().sum()<4: return np.nan
    top=0.0
    for h,v in [(0,sfc_v(t,stn))]+[(h,x[h]) for h in HS]:
        if not np.isfinite(v): continue
        if v<=0: top=h
        else: return top
    return 9999
sp=pd.read_csv('speed_spans.csv',parse_dates=['start','end']); ev=pd.read_csv('speed_events.csv')
R=[]
for r in sp.itertuples():
    for t in pd.date_range(r.start-pd.Timedelta('3h'),r.end+pd.Timedelta('3h'),freq='h'):
        k=prof(t,'kumagaya'); c=prof(t,'katsuura')
        R.append(dict(event=r.event,t=t,inev=r.start<=t<=r.end,dK=ndepth(t,'kumagaya','熊谷'),dM=ndepth(t,'mito','水戸'),
            **{f'dv{h}':(c[h]-k[h]) if (k is not None and c is not None) else np.nan for h in [582,1164,2038,2620]},
            **{f'vK{h}':(k[h] if k is not None else np.nan) for h in [582,1164,2038,2620]},
            **{f'vC{h}':(c[h] if c is not None else np.nan) for h in [582,1164,2038,2620]}))
R=pd.DataFrame(R); R=R[R[['dK','dM']].notna().any(axis=1)]
R.to_csv('wp_depth_event_hours.csv',index=False)
Ri=R[R.inev]
print('hours',len(Ri),'events',Ri.event.nunique())
print('熊谷の北風の層の上端(m)'); print(Ri.dK.value_counts().sort_index().to_string())
print('水戸'); print(Ri.dM.value_counts().sort_index().to_string())
pd.options.display.width=220

# 冬の全時刻(11〜3月, 2020-2025)の熊谷の北風の層の上端
hrs=sorted(set(t for t,s,h in P.index if s=='kumagaya' and t.month in (11,12,1,2,3)))
allK=pd.Series([ndepth(t,'kumagaya','熊谷') for t in hrs],index=hrs).dropna()
allM=pd.Series([ndepth(t,'mito','水戸') for t in hrs],index=hrs).dropna()
bins=[-1,0,291,582,873,1164,1455,1747,2038,2329,2620,99999]
for nm,s,se in [('熊谷',allK,Ri.dK),('水戸',allM,Ri.dM)]:
    print(nm,'全時刻',len(s),' 事例中',se.notna().sum())
    print(pd.DataFrame({'全時刻%':(pd.cut(s,bins).value_counts(sort=False)/len(s)*100).round(1),'事例中%':(pd.cut(se.dropna(),bins).value_counts(sort=False)/se.notna().sum()*100).round(1)}).to_string())
allK.to_csv('wp_depth_kumagaya_all.csv')
