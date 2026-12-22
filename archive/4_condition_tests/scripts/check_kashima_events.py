"""線がほぼ鹿島灘の海岸だけの事例(viewer/events.json の ks)を、銚子の風の南北成分で型に分け、目視で最初に見る事例を無作為に選ぶ。
型: 北東 = 銚子の南風成分の事例平均が -1 m/s 以下、南東〜南 = +1 m/s 以上、間 = それ以外。
使い方: python3 check_kashima_events.py <hourly.pkl> <data> <viewer>   出力: <data>/kashima_events.csv"""
import json, sys, pickle, numpy as np, pandas as pd
A = pickle.load(open(sys.argv[1], 'rb')); D, V = sys.argv[2:4]
ev = json.load(open(f'{V}/events.json'))['events']; R = []
for x in [x for x in ev if x.get('ks')]:
    t = pd.date_range(x['start'], x['end'], freq='h'); o = dict(no=x['id'], start=x['start'], hours=x['dur'], cls=x['cls'], cad=bool(x.get('cad')))
    for n in ('銚子', '鹿嶋', '鉾田', '日立', '水戸'):
        a = A[n].reindex(t); r = np.radians(a.wd); c = a.ws == 0
        o[n + '_東風'] = (a.ws * np.sin(r)).mask(c, 0).mean(); o[n + '_南風'] = (-a.ws * np.cos(r)).mask(c, 0).mean(); o[n + '_気温'] = a.temp.mean()
    s = o['銚子_南風']; o['type'] = '北東' if s <= -1 else '南東〜南' if s >= 1 else '間'; R.append(o)
R = pd.DataFrame(R).round(1); R['pick'] = False
for k, n in (('北東', 5), ('南東〜南', 3), ('間', 2)): R.loc[R[R.type == k].sample(n, random_state=0).index, 'pick'] = True
R.to_csv(f'{D}/kashima_events.csv', index=False)
print(len(R)); print(pd.crosstab(R.type, R.cls)); print(R.groupby('type').cad.sum())
g = R.groupby('type')[[c for c in R if '_' in c]].median().T; print(g)
for a, b in (('鹿嶋', '鉾田'), ('鹿嶋', '日立'), ('銚子', '水戸')): print(a, '-', b, (R[a + '_気温'] - R[b + '_気温']).describe()[['25%', '50%', '75%']].round(1).tolist())
print(R[R.pick][['no', 'start', 'hours', 'type', 'cad']].sort_values(['type', 'no']).to_string(index=False))
