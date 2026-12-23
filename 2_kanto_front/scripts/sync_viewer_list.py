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
W=pd.read_csv(D+'wind_dir_events.csv').set_index('event')   # 風向のそろい方(archive/4_condition_tests/scripts/kanto_wind_dir_events.py)。cw = 暖気側、cc = 寒気側、dw = 確認用の印(1 = 暖気側が0.5未満、2 = 暖気側の地点が3つ未満で計算できない)
for e in M['events']:
    for k in ('cw','cc','dw'): e.pop(k,None)
    if e['cls'] in FR and e['id'] in W.index:
        q=W.loc[e['id']]; e.update({k:round(float(v),2) for k,v in (('cw',q.Cw),('cc',q.Cc)) if v==v}); d=2 if q.Cw!=q.Cw else 1 if q.Cw<.5 else 0
        if d: e['dw']=d
json.dump(M,open('events.json','w'),ensure_ascii=False,separators=(',',':')); n=lambda k:sum(1 for e in f if e.get(k)); ty=lambda k:sum(1 for e in f if k in e.get('ty','')); N=len(f); ex=sum(e['cls']=='ex' for e in M['events'])
s=open('index.html').read(); old=int(re.search(r'局地前線\((\d+)事例\)',s)[1]); s=s.replace(f'{old}事例',f'{N}事例')
for pat,v in ((r'(判定した)\d+(事例を外した)',ex),(r'(人の判定で外した事例\()\d+(事例\))',ex),(r'(外した)\d+(事例: 天)',ex),(r'(以前の226事例にない事例\()\d+(事例\))',n('nw')),(r'(今回の条件で外れた事例\()\d+(事例\))',RM),(r'(変えて外れた)\d+(事例。)',RM),(r'(今回の条件で加わった事例\()\d+(事例\))',n('ad')),(r'(変えて加わった)\d+(事例\(前)',n('ad')),(r'(房総の決まりをなくして加わった事例\()\d+(事例\))',n('bo')),(r'(なくしたことで加わった)\d+(事例)',n('bo')),(r"(加わった)\d+(事例\(以前)",n('nw')),(r'(>南の型\()\d+(事例\))',ty('南')),(r'(>東の型\()\d+(事例\))',ty('東')),(r"('南の型\()\d+(事例\)=)",ty('南')),(r'(。東の型\()\d+(事例、CAD)',ty('東')),(r'(重なる CAD\()\d+(事例\))',n('cad')),(r"('CAD\()\d+(事例\): )",n('cad')),(r'(CAD型\()\d+(事例\))',sum(e.get('ct')==1 for e in f)),(r'(冬型など\()\d+(事例\))',sum(e.get('ct')==3 for e in f)),(r'(風向がそろわない\()\d+(事例\))',sum(e.get('dw')==1 for e in f)),(r'(地点が足りない\()\d+(事例\))',sum(e.get('dw')==2 for e in f))):
    s,k=re.subn(pat,rf'\g<1>{v}\g<2>',s); assert k==1,(pat,k)
open('index.html','w').write(s); print(N,ex,{k:n(k) for k in('nw','cad','ad','bo')},{k:ty(k) for k in '南東'},'外れた',RM)
