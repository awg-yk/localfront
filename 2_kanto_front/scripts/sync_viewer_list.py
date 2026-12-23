import json,re,sys,pandas as pd
D='../data/trial/'; V=pd.read_csv(D+'speed_events.csv').set_index('event'); X=pd.read_csv(D+'event_exclusions.csv').set_index('event'); M=json.load(open('events.json')); FR={'stationary','middle','moving','none'}; CHK=[int(x) for x in sys.argv[1].split(',')]
for e in M['events']:
    i=e['id']; e.pop('chk',None)
    if e['cls'] in ('rm','cadoh'): continue
    if isinstance(X.excluded[i],str): e.update(cls='ex',ex=X.excluded[i])
    else: e.pop('ex',None); e.update(cls=V['class'].get(i,'none'),act=round(float(V.activity[i]),1) if i in V.index else None)
    if i in CHK: e['chk']=1
f=[e for e in M['events'] if e['cls'] in FR]; ids={e['id'] for e in f}
for e in M['events']:
    if 'fr' in e: q=X[X.excluded.isna()&(X.start<=e['end']+':00')&(X.end>=e['start']+':00')]; e['fr']=q.index.tolist()
json.dump(M,open('events.json','w'),ensure_ascii=False,separators=(',',':')); n=lambda k:sum(1 for e in f if e.get(k)); N=len(f); ex=sum(e['cls']=='ex' for e in M['events'])
s=open('index.html').read(); old=int(re.search(r'局地前線\((\d+)事例\)',s)[1]); s=s.replace(f'{old}事例',f'{N}事例')
for pat,v in ((r'(判定した)\d+(事例を外した)',ex),(r'(総観規模の前線\()\d+(事例\))',ex),(r'(外した)\d+(事例: 天)',ex),(r'(加わった事例\()\d+(事例\))',n('nw')),(r"(加わった)\d+(事例\(以前)",n('nw')),(r'(海岸だけ\()\d+(事例\))',n('ks')),(r'(だけにある)\d+(事例)',n('ks')),(r'(重なる CAD\()\d+(事例\))',n('cad')),(r"('CAD\()\d+(事例\): )",n('cad')),(r'(CAD型\()\d+(事例\))',sum(e.get('ct')==1 for e in f)),(r'(冬型など\()\d+(事例\))',sum(e.get('ct')==3 for e in f)),(r'(未確認の事例\()\d+(事例\))',len(CHK)),(r'(先に天気図で確認したい)\d+(事例)',len(CHK))):
    s,k=re.subn(pat,rf'\g<1>{v}\g<2>',s); assert k==1,(pat,k)
open('index.html','w').write(s); print(N,ex,{k:n(k) for k in('nw','ks','cad')},'ks&cad',sum(1 for e in f if e.get('ks') and e.get('cad')))
