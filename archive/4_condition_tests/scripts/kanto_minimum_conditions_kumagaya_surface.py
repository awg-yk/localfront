"""熊谷の地上の条件(南風も東風も 1 m/s 未満)が、前線が熊谷より北へ進んだ時刻を落としていないか"""
import sys; sys.path[:0]=['.','/tmp/claude-0/s/873428040939/scratchpad/min']
import east; from east import *
RR=pd.concat([R0[R0.pct==20],pd.read_pickle(SP+'/min/ext3.pkl').query('~boso')],ignore_index=True); RR=RR[(RR.len>=50)&((RR.dv>=2)|(RR.de>=2))]
A=pickle.load(open(SP+'/hourly.pkl','rb'))
def nosea(s,x=1):
    a=A[s][~A[s].index.duplicated()].reindex(f.index); r=np.radians(a.wd); v=np.where(a.ws==0,0,-a.ws*np.cos(r)); u=np.where(a.ws==0,0,-a.ws*np.sin(r)); return pd.Series(~(v>=x)&~(u<=-x),f.index)&a.ws.notna()
KU=~(f.sfc>=1)&~(f.sfcu<=-1); NO=pd.Series(True,f.index); MA,UT,TT=nosea('前橋'),nosea('宇都宮'),nosea('館林')
up=(ge(f.katm,2)|(E_>=3))&ge(f.kum,1); co=S_|(E_>=3); q0=RR.sort_values('len').groupby('t')[['dv','de']].last().reindex(f.index)
def run3(gr):
    E=events((up&gr).values&np.asarray(f.index.isin(RR.t))&~out,f.index,6); ms=np.array([m[a:b].mean() for a,b in zip(E.start,E.end)]); E=E[~(ms>.4)].reset_index(drop=True)
    ct=[0 if not g0[a:b].mean()>=.5 else 1 if q0.de[a:b].median()>q0.dv[a:b].median() else 2 if f.turn[a:b].mean()<=-30 else 3 for a,b in zip(E.start,E.end)]; E=E[np.array(ct,int)!=2]; return E[share(co,E)>=.5].reset_index(drop=True)
ov=lambda q,a,b:((q.start<=b)&(q.end>=a)).any()
if __name__=='__main__':
    pd.options.display.width=250; on=up&co&f.index.isin(RR.t)&~out; n=RR.groupby('t').apply(lambda x:((x.lat>36.15)&(x.lon<139.8)).any()).reindex(f.index,fill_value=False)
    print('ほかの条件を満たす時刻',int(on.sum()),'うち熊谷の地上で落ちる',int((on&~KU).sum()),' 線の中心が熊谷より北(36.15N以北、139.8E以西)の時刻',int((on&n).sum()),'うち熊谷の地上で落ちる',int((on&n&~KU).sum())); Ea=run3(KU); O=[]
    for k_,g_ in (('今(熊谷)',KU),('なし',NO),('熊谷か前橋',KU|MA),('前橋だけ',MA),('熊谷か前橋か館林か宇都宮',KU|MA|UT|TT)):
        E=run3(g_); new=E[[not ov(Ea,a,b) for a,b in zip(E.start,E.end)]]; h=lambda E:int(((E.end-E.start)/pd.Timedelta('1h')+1).sum()); O.append(dict(熊谷の地上の条件=k_,事例=len(E),のべ時間=h(E),新しい事例=len(new),**{a:hit(E,b) for a,b in G.items()}))
        if k_ in('なし','熊谷か前橋'): lg=[(str(a)[:13],str(b)[:13]) for a,b in zip(new.start,new.end)]; print(k_,'新しい',lg)
        if k_=='なし': print('違14',[(r.g,r.id) for r in G['違14'].itertuples() if hit(E,G['違14'].loc[[r.Index]])],'総26の増分',[(r.g,r.id) for r in G['総26'].itertuples() if hit(E,G['総26'].loc[[r.Index]]) and not hit(Ea,G['総26'].loc[[r.Index]])],'187',hit(E,G['良47'][G['良47'].id==187]))
    print(pd.DataFrame(O).to_string(index=False)); E=run3(NO); L=[((a,b),[(x,y) for x,y in zip(Ea.start,Ea.end) if x<=b and y>=a]) for a,b in zip(E.start,E.end)]; d=[int(((b-a)-max(y-x for x,y in z))/pd.Timedelta('1h')) for (a,b),z in L if z]; print('同じ事例で延びた時間: 0時間',sum(x==0 for x in d),' 1〜3',sum(1<=x<=3 for x in d),' 4以上',sum(x>=4 for x in d))
