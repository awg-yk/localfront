import pickle,pandas as pd,numpy as np
D='/home/user/localfront/2_kanto_front/data/'; A=pickle.load(open('/tmp/claude-0/s/873428040939/scratchpad/hourly.pkl','rb')); P=pd.concat([pd.read_csv(D+f,parse_dates=['time'],index_col='time') for f in ('slp_hourly.csv.gz','slp_hourly_surround.csv.gz')],axis=1)
N='北 北北東 北東 東北東 東 東南東 南東 南南東 南 南南西 南西 西南西 西 西北西 北西 北北西'.split()
def w(s,t):
    a=A[s]; 
    if t not in a.index: return '-'
    q=a.loc[t]; q=q.iloc[0] if isinstance(q,pd.DataFrame) else q
    return ('静穏' if not q.ws>0 or np.isnan(q.wd) else N[int(round(q.wd/22.5))%16])+f'{q.ws:.0f}/{q.temp:.0f}'
for e,a,b in [(193,'2020-11-07 17','2020-11-08 01'),(166,'2019-02-24 20','2019-02-25 02'),(246,'2023-12-16 20','2023-12-17 02'),(261,'2024-11-27 18','2024-11-28 02'),(187,'2020-02-17 21','2020-02-18 02'),(16,'2010-03-13 14','2010-03-13 19')]:
    a,b=pd.Timestamp(a),pd.Timestamp(b); T=pd.date_range(a-pd.Timedelta('12h'),b+pd.Timedelta('15h'),freq='h'); q=P.reindex(T); print(f'\n== {e} {a}〜{b}  気圧の谷(最低)の時刻:',{s:f'{q[s].idxmin():%d %H}時 {q[s].min():.0f}' for s in ('新潟','名古屋','静岡','熊谷','東京','銚子','大島','八丈島') if q[s].notna().any()})
    for t in T[::3]: print(f'{t:%d %H}','*' if a<=t<=b else ' ','  '.join(f'{s}:{w(s,t)}' for s in ('熊谷','東京','館山','銚子','大島','三宅島','八丈島')),f" 新潟-銚子 {q['新潟'][t]-q['銚子'][t]:.1f}")
