"""事例の判定や期間を変えたあと、ビューアの一覧(events.json)・事例数の表示(index.html)・期間を切った事例のコマ(ev_*.json)を、data/ の結果に合わせる。検出の条件を変えたときは make_viewer_events.py で作り直す。
使い方(viewer/ で): python3 ../scripts/sync_viewer_list.py"""
import json,re,sys,pandas as pd
D='../data/'; V=pd.read_csv(D+'speed_events.csv').set_index('event'); X=pd.read_csv(D+'event_exclusions.csv').set_index('event'); M=json.load(open('events.json')); FR={'stationary','middle','moving','none'}
Z=pd.read_csv(D+'speed_hourly.csv'); Z=Z[Z.speed.notna()].sort_values(['event','t']); Z['v3']=Z.groupby('event').speed.transform(lambda x:x.rolling(3,center=True,min_periods=2).mean()); SPD={(e,t[:16]):round(float(v),1) for e,t,v in zip(Z.event,Z.t,Z.v3) if v==v}
for e in M['events']:
    i=e['id']; e.pop('chk',None)
    if e['cls'] in ('rm','cadoh','loose','plan'): continue
    if isinstance(X.excluded[i],str): e.update(cls='ex',ex=X.excluded[i])
    else: e.pop('ex',None); e.update(cls=V['class'].get(i,'none'),act=round(float(V.activity[i]),1) if i in V.index else None)
    a,b=X.start[i][:16],X.end[i][:16]
    if (a,b)!=(e['start'],e['end']):
        p=f'ev_{i}.json'; q=json.load(open(p)); lo,hi=(str(pd.Timestamp(x)+pd.Timedelta(h,'h'))[:16] for x,h in ((a,-3),(b,3))); k=[j for j,f in enumerate(q['frames']) if lo<=f['t']<=hi]; q['frames']=[q['frames'][j] for j in k]
        for f in q['frames']: f.update(v=SPD.get((i,f['t'])),**{'in':int(a<=f['t']<=b)})
        for w in (q['prof'] or {}).values(): w['u'],w['v']=[w['u'][j] for j in k],[w['v'][j] for j in k]
        json.dump(q,open(p,'w'),separators=(',',':')); e.update(start=a,end=b,dur=int((pd.Timestamp(b)-pd.Timestamp(a))/pd.Timedelta('1h'))+1); print('期間を変えた',i,a,b,len(k))
for e in M['events']:   # 毎時の速さを data/speed_hourly.csv に合わせる
    if e['cls'] in ('rm','cadoh','loose','plan'): continue
    p=f"ev_{e['id']}.json"; q=json.load(open(p)); w=[SPD.get((e['id'],f['t'])) for f in q['frames']]
    if w!=[f.get('v') for f in q['frames']]:
        for f,v in zip(q['frames'],w): f['v']=v
        json.dump(q,open(p,'w'),separators=(',',':'))
f=[e for e in M['events'] if e['cls'] in FR]; RM=sum(e['cls']=='rm' for e in M['events'])
for e in M['events']:
    if 'fr' in e: q=X[X.excluded.isna()&(X.start<=e['end']+':00')&(X.end>=e['start']+':00')]; e['fr']=q.index.tolist()
for e in M['events']:   # un = まだ目で確認していない(人の判定 label がない)
    e.pop('un',None)
    if e['cls'] in FR and not isinstance(X.label[e['id']],str): e['un']=1
A=pd.read_csv(D+'event_number_map_313.csv').set_index('new')   # nw = 条件②の風1で、冷たい側に海からの風がないことを求めるのをやめて加わった(287事例になく、317事例にある。そのあと静穏のすれ違いを数えないことにして313事例。加わった事例はない)、pw = その1つ前に、風の境を 1 m/s から 0 に変えて加わった(257事例になく、287事例にある)
for e in M['events']:
    for k in ('ad','ag','bb','bg','nw','pw'): e.pop(k,None)
    if e['cls'] in FR: e.update({'nw':1} if not A.no287[e['id']]<=287 else {} if A.no257[e['id']]<=257 else {'pw':1})
T=pd.read_csv(D+'front_types.csv').set_index('event').type; TN=['熱的な型','房総不連続線型','CAD型','東風型','判定できない']   # ft = でき方による型(kanto_front_types.py。一覧を変えたら先に動かし直す)
for e in M['events']: e.pop('ft',None); e.update({'ft':TN.index(T[e['id']])} if e['cls'] in FR else {})
json.dump(M,open('events.json','w'),ensure_ascii=False,separators=(',',':')); n=lambda k:sum(1 for e in f if e.get(k)); N=len(f); ex=sum(e['cls']=='ex' for e in M['events'])
s=open('index.html').read(); old=int(re.search(r'局地前線\((\d+)事例\)',s)[1]); s=s.replace(f'{old}事例',f'{N}事例')
c=lambda k:sum(e['cls']==k for e in f)
s,k=re.subn(r'(\(901〜)\d+(。)',rf'\g<1>{900+ex}\g<2>',s); assert k==1; s,k=re.subn(r'(\(501〜)\d+(。)',rf'\g<1>{500+RM}\g<2>',s); assert k==1; s,k=re.subn(r'(古い順の1〜)\d+(で)',rf'\g<1>{N}\g<2>',s); assert k==1
for pat,v in ((r'(満たすが外した)\d+(事例\(901)',ex),(r'(当てはまらない)\d+(事例\(501)',RM),(r'(入れていない)\d+(事例)',ex+RM),(r'(外した事例\()\d+(事例\))',ex+RM),(r'(>まだ目で確認していない\()\d+(事例\))',n('un')),(r'(局地前線のうち、まだ目で確認していない)\d+(事例)',n('un')),(r'(>1つ前の作り直しで加わった\()\d+(事例\))',n('nw')),(r'(1つ前の作り直しで加わった)\d+(事例: )',n('nw')),(r'(>2つ前の作り直しで加わった\()\d+(事例\))',n('pw')),(r'(2つ前の作り直しで加わった)\d+(事例: )',n('pw')),(r'(停滞\()\d+(事例\))',c('stationary')),(r'(中間\()\d+(事例\))',c('middle')),(r'(移動\()\d+(事例\))',c('moving')),(r'(観測がない)\d+(事例は)',n('nowp'))):
    s,k=re.subn(pat,rf'\g<1>{v}\g<2>',s); assert k==1,(pat,k)
for j in range(5): s,k=re.subn(rf'(<option value="t{j}">[^<(]+\()\d+(事例\))',rf'\g<1>{sum(e.get("ft")==j for e in f)}\g<2>',s); assert k==1,j
open('index.html','w').write(s); print(N,ex,{k:n(k) for k in('cad','un','nw','pw','nowp')},'外れた',RM)
