"""暖気側の海岸の風: [館山か勝浦が 3 m/s 以上で北寄りでない] または [銚子の東風成分が b m/s 以上](事例の半分以上の時刻)"""
import sys; sys.path[:0]=['.','/tmp/claude-0/s/873428040939/scratchpad/min']
from choshi import *
E_=-c.u; C_={'南の型だけ':S_}
for b in (3,4,5,6,7): C_[f'または 銚子の東風成分>={b}']=S_|(E_>=b)
C_['または 銚子の東>=3 かつ 熊谷上空>=8.5']=S_|((E_>=3)&(f.kum>=8.5)); C_['または 銚子の東>=5 かつ 熊谷上空>=8.5']=S_|((E_>=5)&(f.kum>=8.5))
if __name__=='__main__':
    pd.options.display.width=250; base=dict(pct=20,L=50,w=2,kat=2,kum=1,s=1,e=1); loose=dict(pct=30,L=30,w=1,kat=0,kum=0,s=2,e=2); Es={'今':run(**base),'緩20%50km':run(**{**loose,'pct':20,'L':50}),'緩める':run(**loose)}; O=[]
    for n,x in C_.items():
        r=dict(条件=n,**{g:f'{int((share(x,q)>=.5).sum())}/{len(q)}' for g,q in G.items()})
        for k_,E in Es.items():
            e=E[share(x,E)>=.5]; r[k_]=len(e)
            if k_=='緩める': r.update({'緩後'+g:hit(e,G[g]) for g in ('良47','総26','違14','日前線11','CAD85')})
        O.append(r)
    print(pd.DataFrame(O).to_string(index=False)); x=C_['または 銚子の東風成分>=5']
    for g in ('良47','違14'): q=G[g]; s=share(x,q); print(g,'落ちる' if g=='良47' else '残る',[(r.g,r.id) for r in q[(s<.5) if g=='良47' else (s>=.5)].itertuples()])
    q=G['今191']; s=share(x,q); print('今191で落ちる',int((s<.5).sum()),[(r.event,r.label if isinstance(r.label,str) else '','CAD' if r.cad else '') for r in q[s<.5].itertuples()])
    S=pd.read_csv(D+'/trial/loose_sample.csv',parse_dates=['start','end']); print(dict(zip(S.id,(share(x,S)>=.5))))
