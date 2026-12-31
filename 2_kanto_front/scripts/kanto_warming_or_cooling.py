"""線をはさむ5 ℃以上の気温差が、暖気側が暖まってできたのか、寒気側が冷えてできたのかを事例ごとに調べる(2026-12-31、ユーザーの質問「夜に内陸が冷えただけの気温差と本当の前線を区別する方法」)。検出の条件には使わない。
気温差が最大の時刻に線をはさむ5 ℃以上の組の、暖気側・寒気側の地点の平均気温について、事例の開始の back 時間前からの変化を求め、同じ地点の平年の変化(16冬の月・時刻ごとの平均)を引く(dwa・dca)。
型: 暖気側が平年より1 ℃以上暖まった = warm、寒気側だけが平年より1 ℃以上冷えた = cool、どちらもなし = none。注意: 風が強いだけでも夜は冷えにくいので、warm がすべて暖気の流れ込みとは限らない。
出力: <data>/warming_or_cooling.csv と画面。使い方: python3 kanto_warming_or_cooling.py <hourly.pkl> <data> <viewer>"""
import sys, json, pickle
import numpy as np, pandas as pd
PK, D, V = sys.argv[1:4]; V += '/'; h = pd.Timedelta('1h')
P=pickle.load(open(PK,'rb')); M=json.load(open(V+'events.json')); st=[s['n'] for s in M['st']]; Q=json.load(open(V+'pair.json'))['e']; X=pd.read_csv(f'{D}/event_exclusions.csv',parse_dates=['start','end']).set_index('event')
P={n:P[n][~P[n].index.duplicated()] for n in st}; ix=pd.date_range('2009-10-01','2025-04-30',freq='h'); g=lambda k:pd.DataFrame({n:P[n][k].reindex(ix) for n in st}); T,ws,wd=g('temp'),g('ws'),np.radians(g('wd')); U=(-ws*np.sin(wd)).where(ws!=0,0); W=(-ws*np.cos(wd)).where(ws!=0,0)
C=T.groupby([T.index.month,T.index.hour]).transform('mean'); 
o=[]
for e in M['events']:
    i=e['id']
    if i>1000 or i not in X.index: continue
    F=json.load(open(f'{V}ev_{i}.json'))['frames']; f=Q[str(i)]['f']; k=[j for j,a in enumerate(F) if a['in'] and any(p[2]>=50 for p in f[j][2])]
    if not k: continue
    j=max(k,key=lambda j:max(p[2] for p in f[j][2])); t=pd.Timestamp(F[j]['t']); A=[p for p in f[j][2] if p[2]>=50]; a,b=[sorted({st[p[q]] for p in A}) for q in(0,1)]
    if T.loc[t,a].mean()>T.loc[t,b].mean(): a,b=b,a   # a 寒気側 b 暖気側
    s=X.start[i]-3*h; d=lambda z,n,b0=3:z.loc[t,n].mean()-z.loc[X.start[i]-b0*h,n].mean(); HR=[pd.Timestamp(F[j]['t']) for j in k]; con=[]
    for j2 in k:
        t2=pd.Timestamp(F[j2]['t']); a2,b2=[sorted({st[p[q]] for p in f[j2][2] if p[2]>=50}) for q in(0,1)]
        if T.loc[t2,a2].mean()>T.loc[t2,b2].mean(): a2,b2=b2,a2
        con.append((W.loc[t2,a2].mean(),U.loc[t2,a2].mean(),ws.loc[t2,a2].mean(),W.loc[t2,b2].mean(),U.loc[t2,b2].mean(),ws.loc[t2,b2].mean()))
    c=np.nanmean(con,0); o.append(dict(id=i,label=X.label[i],ex=X.excluded[i],h0=X.start[i].hour,dw=d(T,b),dc=d(T,a),dwa=d(T-C,b),dca=d(T-C,a),dwa6=d(T-C,b,6),dca6=d(T-C,a,6),cv=c[0],cu=c[1],cs=c[2],wv=c[3],wu=c[4],ws=c[5],act=e.get('act')))
O=pd.DataFrame(o); 
# 型と、確認済み・外した事例での割合
O['type'] = np.where(O.dwa > 1, 'warm', np.where(O.dca < -1, 'cool', 'none')); O['type6'] = np.where(O.dwa6 > 1, 'warm', np.where(O.dca6 < -1, 'cool', 'none')); O['group'] = np.where(O.ex.isna(), np.where(O.label.notna(), '確認済み', '未確認'), O.ex); O.drop(columns=['label', 'ex']).round(2).to_csv(f'{D}/warming_or_cooling.csv', index=False)
print(pd.crosstab(O.group, O.type)); print('6時間前からの変化で見た型'); print(pd.crosstab(O.group, O.type6)); K = O[O.ex.isna()]; print('294で型が同じ', (K.type == K.type6).mean().round(2), '暖気側の気温が実際に上がった', (K.dw > 0).sum(), '1 ℃以上', (K.dw > 1).sum()); print(K.groupby('type')[['dw', 'dc', 'cs', 'cv', 'ws', 'act']].median().round(1)); print('cool・未確認', K[(K.type == 'cool') & K.label.isna()].id.tolist())
