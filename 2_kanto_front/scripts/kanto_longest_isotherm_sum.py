"""kanto_longest_isotherm_test.py の出力を、今の線と比べてまとめる。使い方(scripts/ で): python3 kanto_longest_isotherm_sum.py <出力.pkl> <時刻ごとの表.pkl>"""
import sys; sys.path.insert(0,'.')
import pickle,numpy as np,pandas as pd
from scipy.spatial import cKDTree
from kanto_profile_eval import events
from kanto_profile_events import cold_types
from kanto_profile_runs import flags
R=pickle.load(open(sys.argv[1],'rb')); one=pd.Timedelta('1h')
E=pd.read_csv('../data/speed_spans.csv',parse_dates=['start','end']); ev={t:e.event for e in E.itertuples() for t in pd.date_range(e.start,e.end,freq='h')}
dist=lambda a,b:float(cKDTree(b).query(a)[0].mean())
def jump(a,b):   # 1時間の、線に直角な移動の中央値(kanto_speed.step_speed と同じ考え)
    d,j=cKDTree(a['xy']).query(b['xy'],distance_upper_bound=40); m=np.isfinite(d)
    return np.nan if m.sum()<10 else float(np.median(((b['xy'][m]-a['xy'][j[m]])*a['wn'][j[m]]).sum(1)))
def full(a,b): return dist(b['xy'],a['xy'])   # 線全体がどれだけ離れたか
r=[];J=[]
for t,e in ev.items():
    if t not in R: continue
    n,s=R[t]; n0=n[0] if n else None; s0=s[0] if s else None
    x=dict(t=t,e=e,now=bool(n),iso=bool(s))
    if n: x.update(nl=n0['len'],nG=n0['G'],nf=n0['ff'],ndt=np.nanmax([m['dt'] for m in n]) if any(m['dt']==m['dt'] for m in n) else np.nan)
    if s: x.update(sl=s0['len'],sG=s0['G'],sf=s0['ff'],sdt=s0['dt'],k=len(s),spread=max(m['c'] for m in s)-min(m['c'] for m in s),alt=max([dist(m['xy'],s0['xy']) for m in s[1:]],default=0))
    if n and s: x['dd']=dist(s0['xy'],np.concatenate([m['xy'] for m in n]))
    if ev.get(t+one)==e and t+one in R:
        n2,s2=R[t+one]
        if n and s and n2 and s2: J.append((abs(jump(n0,n2[0])),abs(jump(s0,s2[0])),full(n0,n2[0]),full(s0,s2[0]),abs(s2[0]['c']-s0['c'])))
    r.append(x)
X=pd.DataFrame(r); print('310事例の時刻(風の条件あり)',len(X),X[['now','iso']].mean().round(3).to_dict())
print(X[['nl','sl','nG','sG','nf','sf','ndt','sdt','dd','k','spread','alt']].describe().loc[['25%','50%','75%']].round(1).to_string())
print('5℃以上: 今',(X.ndt>=5).mean().round(3),'等温線',(X.sdt>=5).mean().round(3)); print('ずれ >10km',(X.dd>10).mean().round(3),'>20km',(X.dd>20).mean().round(3),'候補どうしの離れ >20km',(X.alt>20).mean().round(3))
J=pd.DataFrame(J,columns=['今 直角','等温線 直角','今 全体','等温線 全体','温度の変化']); print(len(J)); print(J.describe().loc[['50%','75%']].round(1).to_string()); print('1時間に20 km以上ずれる',(J[['今 全体','等温線 全体']]>=20).mean().round(3).to_dict())
f=flags('../data'); S=pd.Series(False,f.index); N=S.copy()
for t,(n,s) in R.items(): N[t]=any(m['dt']>=5 for m in n); S[t]=bool(s) and s[0]['dt']>=5
a,b=(events(q.values,q.index,6) for q in(N,S)); ov=lambda P,Q:[bool(((Q.start<=y)&(Q.end>=x)).any()) for x,y in zip(P.start,P.end)]
o=np.array(ov(E,b)); print('①〜③ 今',len(a),' 等温線',len(b),' 今のうち残る',sum(ov(a,b)),' 等温線だけ',sum(~np.array(ov(b,a)))); print('310のうち残る',o.sum()); X.to_pickle(sys.argv[2])
J=pd.read_csv('../data/event_exclusions.csv'); L=E.merge(J[['event','label']],on='event'); L['keep']=o; L=L[L.label.notna()]; print('目で確かめた',len(L),'残る',L.keep.sum(),'消える',L.event[~L.keep].tolist())
