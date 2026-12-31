"""試し(2026-12-30、ユーザー「どっちのグループに引くか悩むときは、こういう風にグループで分かれているんでしょうね」): 気温差の上位10の三角形を隣り合うかたまりに分け、黒と紫の線が離れる時刻と比べる。使い方: python3 kanto_triangle_group_test.py(scripts の中で)"""
import sys; sys.argv=['x','../viewer','x']; sys.path.insert(0,'.')
import json,numpy as np,pandas as pd
from multiprocessing import Pool
from scipy.spatial import cKDTree
import explain_triangle_rank as Q
def groups(top):
    seen=set(); G=[]
    for k in top:
        if k in seen: continue
        st,g=[k],set()
        while st:
            x=st.pop()
            if x in g: continue
            g.add(x); st+=[j for j in Q.TR.neighbors[x] if j in top and j not in g]
        seen|=g; G.append(g)
    return sorted(G,key=len,reverse=True)
def tri(q):
    d=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))]; x=np.arange(0,d[-1],2.5); return Q.TR.find_simplex(np.c_[np.interp(x,d,q[:,0]),np.interp(x,d,q[:,1])])
def one(e):
    o=[]
    for f,z in zip(json.load(open(f"../viewer/ev_{e['id']}.json"))['frames'],Q.R[str(e['id'])]):
        L=[m for m in f['lines'] if m['ok'] == 1]
        if not f['in'] or not L or not z: continue
        T=Q.temp(f); a,b=Q.XY(L[0]['p']),Q.XY(np.array(z[1])/1000); dd=(np.median(cKDTree(a).query(b)[0])+np.median(cKDTree(b).query(a)[0]))/2; r=[e['id'],f['t'],dd]
        for g in (0,1):
            _,k=Q.rank(T,g); G=groups(set(np.flatnonzero((k>0)&(k<=10)))); ka,kb=tri(a),tri(b); ha=[np.isin(ka,list(x)).sum() for x in G]; hb=[np.isin(kb,list(x)).sum() for x in G]
            r+=[len(G[1]) if len(G)>1 else 0, len(G), int(np.argmax(ha)) if max(ha) else -1, int(np.argmax(hb)) if max(hb) else -1]
        o.append(r)
    return o
if __name__=='__main__':
    with Pool(4) as p: D=pd.DataFrame([r for o in p.imap(one,[e for e in Q.M['events'] if e['cls'] in Q.CLS],chunksize=8) for r in o],columns=['id','t','dd','s0','n0','a0','b0','s1','n1','a1','b1'])
    print(len(D),'黒と紫の離れ >20km',(D.dd>20).sum(),'>10km',(D.dd>10).sum())
    for g in '01':
        two=D['s'+g]>=3; dif=(D['a'+g]!=D['b'+g])&(D['a'+g]>=0)&(D['b'+g]>=0)
        print('気温差' if g=='0' else '傾度','かたまりの数',D['n'+g].mean().round(2),'2番目が3個以上の割合',two.mean().round(3)); print('   離れ>10km: 分かれる時',(D.dd>10)[two].mean().round(3),'分かれない時',(D.dd>10)[~two].mean().round(3),' >20km',(D.dd>20)[two].mean().round(3),(D.dd>20)[~two].mean().round(3)); w=D.dd>20; print('   離れ>20kmのうち 分かれる',two[w].mean().round(2),' 別のかたまりを通る',dif[w].mean().round(2),' 離れ≤10kmで別のかたまり',dif[D.dd<=10].mean().round(3))
    print(D[D.dd>20].groupby('id').size().sort_values(ascending=False).head(8).to_dict()); print(D[D.id==1][['t','dd','s0','n0','a0','b0','s1','a1','b1']].round(1).to_string())
