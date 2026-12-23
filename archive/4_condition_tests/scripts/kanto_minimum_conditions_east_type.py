"""東の型(銚子の東風成分 ≥ 5)の時刻では、勝浦の上空の南風を問わない場合"""
import sys; sys.path[:0]=['.','/tmp/claude-0/s/873428040939/scratchpad/min']
import combo; from final import *
R0=pd.concat([combo.R,pd.read_pickle(SP+'/min/ext2.pkl').query('~boso')],ignore_index=True); g0=combo.g
def run2(pct,L,w,kat,kum,s,e,free=None,coast=None,kume=None,need=.5):
    r=R0[(R0.pct==pct)&(R0.len>=L)&((R0.dv>=w)|(R0.de>=w))]; up=ge(f.katm,kat)&ge(f.kum,kum)
    if free is not None: up=up|((E_>=free)&ge(f.kum,kume if kume is not None else kum))
    E=events((up&~(f.sfc>=s)&~(f.sfcu<=-e)).values&np.asarray(f.index.isin(r.t))&~out,f.index,6); ms=np.array([m[a:b].mean() for a,b in zip(E.start,E.end)]); E=E[~(ms>.4)].reset_index(drop=True); q=r.sort_values('len').groupby('t')[['dv','de']].last().reindex(f.index)
    ct=[0 if not g0[a:b].mean()>=.5 else 1 if q.de[a:b].median()>q.dv[a:b].median() else 2 if f.turn[a:b].mean()<=-30 else 3 for a,b in zip(E.start,E.end)]; E=E[np.array(ct)!=2]
    return E[share(coast,E)>=need] if coast is not None else E
if __name__=='__main__':
    pd.options.display.width=250; base=dict(pct=20,L=50,w=2,kat=2,kum=1,s=1,e=1); loose=dict(pct=30,L=30,w=1,kat=0,kum=0,s=2,e=2); X5=C_['または 銚子の東風成分>=5']; O=[]
    for n,p in (('今',base),('緩める(風の形だけ)',{**base,**dict(kat=0,kum=0,s=2,e=2)}),('緩める',loose)):
        for t_,kw in (('海岸あり',dict(coast=X5)),('+東の型は勝浦上空を問わない',dict(coast=X5,free=5)),('+さらに東の型は熊谷上空>=8.5',dict(coast=X5,free=5,kume=8.5))):
            E=run2(**p,**kw); O.append(dict(条件=n+t_,事例=len(E),**{k_:hit(E,q) for k_,q in G.items()},**{'1079':hit(E,G['CAD85'].loc[[78]])}))
            if 'free' in kw and 'kume' not in kw: print(n,E[(E.start<'2024-02-07')&(E.end>'2024-02-04')].astype(str).values.tolist(), '違14で残る',[(r.g,r.id) for r in G['違14'].itertuples() if hit(E,G['違14'].loc[[r.Index]])])
    print(pd.DataFrame(O).to_string(index=False))
