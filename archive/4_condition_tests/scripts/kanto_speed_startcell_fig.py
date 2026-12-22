"""速度をどの格子の値にするかの説明図と比較地図。2_kanto_front/scripts/ で、PYTHONPATH に . と archive/4_condition_tests/scripts を入れて実行(引数 = 出力先。標高タイルは <出力先>/dem)"""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from multiprocessing import Pool
from scipy.spatial import cKDTree
import kanto_speed_startcell_test as S, kanto_speed_map as M, kanto_speed as KS, kanto_grid as K
from kanto_dem import load_dem, draw_relief
plt.rcParams['font.family']='IPAGothic'; O=sys.argv[1]; INK,RED='#13213C','#B8451A'
if __name__=='__main__':
    E,sea,px,py=load_dem('../viewer',O+'/dem')
    # 図1: 考え方
    M.init(S.HP,S.SP,S.D); a,b=(KS.hour_state(pd.Timestamp(t)) for t in ('2023-12-15 20:00','2023-12-15 23:00'))
    ll=lambda p:(p[0]/K.KX+140,p[1]/K.KY+36); ok=np.isfinite(a['n']).all(1); A,Nn=a['P'][ok],a['n'][ok]
    d,j=cKDTree(A).query(b['P'],distance_upper_bound=60); m=np.flatnonzero(np.isfinite(d)); i=m[np.argmin([np.hypot(*(np.array(ll((A[j[q]]+b['P'][q])/2))-[140.0,35.85])) for q in m])]
    p0,p1=A[j[i]],b['P'][i]; q1=b['P'][cKDTree(b['P']).query(p0)[1]]
    vm,vs=[-((e-p0)*Nn[j[i]]).sum()/3 for e in (p1,q1)]; print(vm,vs)
    fig,ax=plt.subplots(1,2,figsize=(15,6.7),layout='constrained')
    for x,end,cen,v,tt in ((ax[0],p1,(p0+p1)/2,vm,'今の方法: 移動の真ん中の格子'),(ax[1],q1,p0,vs,'考えていた方法: スタート地点の格子')):
        x.imshow(np.where(sea,1.,0.),cmap=matplotlib.colors.ListedColormap(['#F3F0E8','#C9DDEF']),extent=(0,E.shape[1],E.shape[0],0))
        for g in np.arange(139.575,140.5,.05): x.axvline(px(g),color='#D5D0C2',lw=.8,zorder=1)
        for g in np.arange(35.525,36.15,.05): x.axhline(py(g),color='#D5D0C2',lw=.8,zorder=1)
        for s,c in ((a,'#8A94A3'),(b,INK)): x.plot(px(s['P'][:,0]/K.KX+140),py(s['P'][:,1]/K.KY+36),'.',ms=7,color=c)
        lo,la=[round(round(z/.05)*.05,2) for z in ll(cen)]
        x.add_patch(plt.Rectangle((px(lo-.025),py(la+.025)),px(lo+.025)-px(lo-.025),py(la-.025)-py(la+.025),fc='#FFC629',ec=INK,lw=2.5,zorder=4))
        f=lambda p:(px(ll(p)[0]),py(ll(p)[1])); x.annotate('',f(end),f(p0),arrowprops=dict(arrowstyle='-|>',color=RED,lw=4,mutation_scale=28,shrinkA=0,shrinkB=0),zorder=5); x.plot(*f(p0),'o',ms=11,color=RED,zorder=6)
        x.text(px(lo+.06),py(la-(.0 if cen is not p0 else .055)),f'この格子 = {v:.1f} km/h',color=INK,fontsize=20,va='center',bbox=dict(fc='white',ec='none',alpha=.9,pad=4),zorder=6)
        x.set_xlim(px(139.65),px(140.4)); x.set_ylim(py(35.6),py(36.08)); x.set_xticks([]); x.set_yticks([]); x.set_title(tt,fontsize=25,color=INK,pad=14)
        x.legend([Line2D([],[],color='#8A94A3',lw=4),Line2D([],[],color=INK,lw=4),Line2D([],[],color=RED,lw=4)],['20時の前線','23時の前線','3時間の移動'],fontsize=18,loc='upper left',framealpha=.95)
    fig.savefig(O+'/speed_cell_choice.png',dpi=110,facecolor='white',bbox_inches='tight',pad_inches=.15); plt.close(fig)
    # 図2: 地図
    sp=pd.read_csv(f'{S.D}/speed_spans.csv',parse_dates=['start','end'])
    with Pool(None,initializer=M.init,initargs=(S.HP,S.SP,S.D)) as p: P=pd.concat([r for r in p.imap_unordered(S.one,[(int(r.event),r.start,r.end) for r in sp.itertuples()],chunksize=4) if r is not None])
    P['lon']=(np.round((P.x/K.KX+140)/.05)*.05).round(2); P['lat']=(np.round((P.y/K.KY+36)/.05)*.05).round(2)
    c=P.groupby(['k','lat','lon','event','t']).v.median().groupby(['k','lat','lon','event']).median().reset_index(); c['type']=np.where(c.v>=2,'adv',np.where(c.v<=-2,'ret','stall'))
    fig,ax=plt.subplots(2,3,figsize=(16,12.2),layout='constrained')
    for r,(k,kn) in enumerate((('mid','今: 真ん中の格子'),('fwd','スタート地点の格子'))):
        for x,(t,cm,hi,nm) in zip(ax[r],(('adv','Reds',10,'暖気移流の速さ'),('stall','Purples',64,'停滞した事例の数'),('ret','Blues',10,'寒気移流の速さ'))):
            z=c[(c.k==k)&(c.type==t)].groupby(['lat','lon']).v.agg(n='size',m=lambda q:q.abs().median()).reset_index(); z=z[z.n>=(10 if t=='stall' else 5)]; val=z.n if t=='stall' else z.m; print(k,t,len(z),val.max())
            draw_relief(x,E,sea); cmap,nr=plt.get_cmap(cm),plt.Normalize(0,hi)
            for la,lo,v in zip(z.lat,z.lon,val): x.add_patch(plt.Rectangle((px(lo-.025),py(la+.025)),px(lo+.025)-px(lo-.025),py(la-.025)-py(la+.025),color=cmap(nr(v)),alpha=.75,lw=0))
            x.set_xlim(px(138.9),px(140.95)); x.set_ylim(py(34.9),py(36.85)); x.set_xticks([]); x.set_yticks([])
            if r==0: x.set_title(nm,fontsize=24,color=INK)
            if t=='adv': x.set_ylabel(kn,fontsize=24,color=INK,labelpad=12)
            if r==1: cb=fig.colorbar(plt.cm.ScalarMappable(norm=nr,cmap=cmap),ax=ax[:,list(ax[1]).index(x)],location='bottom',shrink=.85,extend='neither' if t=='stall' else 'max',aspect=28); cb.ax.tick_params(labelsize=16); cb.set_label('事例' if t=='stall' else 'km/h',fontsize=17)
    fig.savefig(O+'/speed_cell_choice_maps.png',dpi=100,facecolor='white')
