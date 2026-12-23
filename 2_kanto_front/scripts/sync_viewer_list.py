"""事例の判定や期間を変えたあと、ビューアの一覧(events.json)・事例数の表示(index.html)・期間を切った事例のコマ(ev_*.json)を、data/trial の結果に合わせる。検出の条件を変えたときは make_viewer_events.py で作り直す。
使い方(viewer/ で): python3 ../scripts/sync_viewer_list.py"""
import json,re,sys,pandas as pd
D='../data/trial/'; V=pd.read_csv(D+'speed_events.csv').set_index('event'); X=pd.read_csv(D+'event_exclusions.csv').set_index('event'); M=json.load(open('events.json')); FR={'stationary','middle','moving','none'}
Z=pd.read_csv(D+'speed_hourly.csv'); Z=Z[Z.speed.notna()].sort_values(['event','t']); Z['v3']=Z.groupby('event').speed.transform(lambda x:x.rolling(3,center=True,min_periods=2).mean()); SPD={(e,t[:16]):round(float(v),1) for e,t,v in zip(Z.event,Z.t,Z.v3) if v==v}
for e in M['events']:
    i=e['id']; e.pop('chk',None)
    if e['cls'] in ('rm','cadoh','loose'): continue
    if isinstance(X.excluded[i],str): e.update(cls='ex',ex=X.excluded[i])
    else: e.pop('ex',None); e.update(cls=V['class'].get(i,'none'),act=round(float(V.activity[i]),1) if i in V.index else None)
    a,b=X.start[i][:16],X.end[i][:16]
    if (a,b)!=(e['start'],e['end']):
        p=f'ev_{i}.json'; q=json.load(open(p)); lo,hi=(str(pd.Timestamp(x)+pd.Timedelta(h,'h'))[:16] for x,h in ((a,-3),(b,3))); k=[j for j,f in enumerate(q['frames']) if lo<=f['t']<=hi]; q['frames']=[q['frames'][j] for j in k]
        for f in q['frames']: f.update(v=SPD.get((i,f['t'])),**{'in':int(a<=f['t']<=b)})
        for w in (q['prof'] or {}).values(): w['u'],w['v']=[w['u'][j] for j in k],[w['v'][j] for j in k]
        json.dump(q,open(p,'w'),separators=(',',':')); e.update(start=a,end=b,dur=int((pd.Timestamp(b)-pd.Timestamp(a))/pd.Timedelta('1h'))+1); print('期間を変えた',i,a,b,len(k))
f=[e for e in M['events'] if e['cls'] in FR]; RM=sum(e['cls']=='rm' for e in M['events'])
for e in M['events']:
    if 'fr' in e: q=X[X.excluded.isna()&(X.start<=e['end']+':00')&(X.end>=e['start']+':00')]; e['fr']=q.index.tolist()
for e in M['events']:   # un = まだ目で確認していない(人の判定 label がない)
    for k in ('cw','cc','dw','ad','nw','ks','un'): e.pop(k,None)
    if e['cls'] in FR and not isinstance(X.label[e['id']],str): e['un']=1
    else: e.pop('bo',None)   # 確認が済んだら「先に見たい」から外す
json.dump(M,open('events.json','w'),ensure_ascii=False,separators=(',',':')); n=lambda k:sum(1 for e in f if e.get(k)); ty=lambda k:sum(1 for e in f if k in e.get('ty','')); N=len(f); ex=sum(e['cls']=='ex' for e in M['events'])
s=open('index.html').read(); old=int(re.search(r'局地前線\((\d+)事例\)',s)[1]); s=s.replace(f'{old}事例',f'{N}事例')
c=lambda k:sum(e['cls']==k for e in f)
for pat,v in ((r'(検出した)\d+(事例から)',N+ex),(r'(天気図や上空の風を見て外した)\d+(事例)',ex),(r'(条件を変えて当てはまらなくなった)\d+(事例)',RM),(r'(入れていない)\d+(事例)',ex+RM),(r'(外した事例\()\d+(事例\))',ex+RM),(r'(先に見たい房総の前線\()\d+(事例\))',n('bo')),(r'(加わった事例のうち、まだ目で確認していない)\d+(事例)',n('bo')),(r'(>まだ目で確認していない\()\d+(事例\))',n('un')),(r'(局地前線のうち、まだ目で確認していない)\d+(事例)',n('un')),(r'(停滞\()\d+(事例\))',c('stationary')),(r'(中間\()\d+(事例\))',c('middle')),(r'(移動\()\d+(事例\))',c('moving')),(r'(>南の型\()\d+(事例\))',ty('南')),(r'(>東の型\()\d+(事例\))',ty('東')),(r"('南の型\()\d+(事例\)=)",ty('南')),(r'(。東の型\()\d+(事例、CAD)',ty('東')),(r'(CAD と重なる\()\d+(事例\))',n('cad')),(r"('CAD\()\d+(事例\): )",n('cad'))):
    s,k=re.subn(pat,rf'\g<1>{v}\g<2>',s); assert k==1,(pat,k)
open('index.html','w').write(s); print(N,ex,{k:n(k) for k in('cad','bo','un')},{k:ty(k) for k in '南東'},'外れた',RM)
