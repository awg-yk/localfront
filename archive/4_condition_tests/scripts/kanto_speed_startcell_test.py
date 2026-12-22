"""試し(2026-12-22): 3時間の移動の速度を、どの格子の値にするかの比較。mid = 移動の真ん中(今の地図)、fwd = スタート地点の格子から3時間後の線の最も近い点へ、start = 今と同じ組で前の時刻の点の格子。2_kanto_front/scripts/ で実行する。"""
import sys; sys.path.insert(0,'/home/user/localfront/2_kanto_front/scripts')
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.spatial import cKDTree
import kanto_speed_map as M, kanto_speed as KS, kanto_grid as K
from kanto_speed_cells import REG
HP='/tmp/claude-0/s/873428040939/scratchpad/hourly.pkl'; SP='../data/kanto_amedas_stations_alt200.csv'; D='../data'
def one(a):
    e,s,f=a; H=pd.date_range(s,f,freq='h'); st={t:KS.hour_state(t) for t in H}; out=[]
    for t0,t1 in zip(H[:-3],H[3:]):
        A,B=st[t0],st[t1]
        if not(A and B): continue
        ok=np.isfinite(A['n']).all(1)
        if ok.sum()<KS.NMIN: continue
        d,j=cKDTree(A['P'][ok]).query(B['P'],distance_upper_bound=60.); m=np.isfinite(d)
        if m.sum()>=KS.NMIN:
            pa,pb,n=A['P'][ok][j[m]],B['P'][m],A['n'][ok][j[m]]; v=np.round(-((pb-pa)*n).sum(1)/3,2)
            for k,p in (('mid',(pa+pb)/2),('start',pa)): out.append(pd.DataFrame(dict(k=k,event=e,t=t1,x=p[:,0],y=p[:,1],v=v)))
        # スタート地点から探す(前の線の各点 → 3時間後の線の最も近い点)
        d,j=cKDTree(B['P']).query(A['P'][ok],distance_upper_bound=60.); m=np.isfinite(d)
        if m.sum()>=KS.NMIN:
            pa,pb,n=A['P'][ok][m],B['P'][j[m]],A['n'][ok][m]; out.append(pd.DataFrame(dict(k='fwd',event=e,t=t1,x=pa[:,0],y=pa[:,1],v=np.round(-((pb-pa)*n).sum(1)/3,2))))
    return pd.concat(out) if out else None
if __name__=='__main__':
    sp=pd.read_csv(f'{D}/speed_spans.csv',parse_dates=['start','end'])
    with Pool(None,initializer=M.init,initargs=(HP,SP,D)) as p: P=pd.concat([r for r in p.imap_unordered(one,[(int(r.event),r.start,r.end) for r in sp.itertuples()],chunksize=4) if r is not None])
    P['lon']=(np.round((P.x/K.KX+140)/.05)*.05).round(2); P['lat']=(np.round((P.y/K.KY+36)/.05)*.05).round(2)
    c=P.groupby(['k','lat','lon','event','t']).v.median().groupby(['k','lat','lon','event']).median().reset_index()
    c['type']=np.where(c.v>=2,'adv',np.where(c.v<=-2,'ret','stall')); ref=pd.read_csv(f'{D}/speed_map_bytype.csv')
    T=pd.read_csv(f'{D}/stall_terrain_cells.csv')[['clat','clon','coast_km']]; c=c.merge(T,left_on=['lat','lon'],right_on=['clat','clon'],how='left'); c['win']=c.event.map(sp.set_index('event').start.apply(lambda t:t.year+(t.month>=7)))
    rng=np.random.default_rng(20261222); ys=np.sort(c.win.unique()); W=np.stack([np.bincount(rng.integers(0,len(ys),len(ys)),minlength=len(ys)) for _ in range(2000)]); BD=[0,5,10,20,30,50,999]
    def wm(v,w):
        o=np.argsort(v); v=v[o]; q=np.cumsum(w[:,o],1); return v[np.minimum((q<q[:,-1:]/2).sum(1),len(v)-1)]
    for k,g in c.groupby('k'):
        R=[]; B=[]
        for a,b in zip(BD[:-1],BD[1:]):
            q=g[(g.coast_km>=a)&(g.coast_km<b)]; n=q.groupby('win').size().reindex(ys,fill_value=0).values; z=q[q.type=='stall'].groupby('win').size().reindex(ys,fill_value=0).values
            R.append(round(z.sum()/n.sum()*100)); B.append((W@z)/(W@n))
        B=np.array(B); print(k,'海岸距離別の停滞%',R,'5-10kmが最大の回',round((B.argmax(0)==1).mean()*100),'%')
        for nm in ('千葉県東部・九十九里','36.0°N以北','東京湾の北岸〜千葉県北西部'):
            q=g[REG[nm](g)]; bb=[]
            for t in ('adv','ret'):
                e=q[q.type==t].groupby(['event','win']).v.median().abs().reset_index(); bb.append(wm(e.v.values,W[:,np.searchsorted(ys,e.win.values)]))
            print('   ',nm,'暖-寒 95%',np.percentile(bb[0]-bb[1],[2.5,97.5]).round(1))
    maps={}
    for k,g in c.groupby('k'):
        print(k,len(g),(g.type.value_counts(normalize=True)*100).round(1).to_dict())
        for nm,f in REG.items():
            q=g[f(g)]; r=[q[q.type==t].groupby('event').v.median().abs().median() for t in('adv','ret')]; print('   ',nm,np.round(r,1),'停滞%',round((q.type=='stall').mean()*100))
        for t in('adv','stall','ret'):
            z=g[g.type==t].groupby(['lat','lon']).v.agg(n='size',m=lambda x:x.abs().median()); maps[k,t]=z.n if t=='stall' else z[z.n>=5].m
        print('   停滞上位',maps[k,'stall'].nlargest(4).to_dict())
    for k in('start','fwd'):
        for t in('adv','stall','ret'):
            a,b=maps['mid',t].align(maps[k,t],join='outer' if t=='stall' else 'inner',fill_value=0 if t=='stall' else None); print(k,t,'相関',round(a.corr(b),2),'セル',len(a),'差の中央値',round((b-a).abs().median(),2))
    print('mid一致',all(abs(maps['mid','stall'].max()-ref[ref.type=='stall'].value.max())<1 for _ in [0]))
