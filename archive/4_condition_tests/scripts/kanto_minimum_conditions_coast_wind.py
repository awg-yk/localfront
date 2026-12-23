"""沿岸の地点の風速が、判定済みの事例を分けるか。最低条件の試しの続き(kanto_minimum_conditions_combos.py の run を使う)"""
import sys,pickle; sys.path[:0]=['.','/tmp/claude-0/s/873428040939/scratchpad/min']
from combo import *
A=pickle.load(open(SP+'/hourly.pkl','rb')); ST=['館山','勝浦','銚子','水戸','つくば（館野）','鉾田','横芝光','熊谷']; ST=[s for s in ST if s in A]; W=pd.DataFrame({s:A[s].ws[~A[s].index.duplicated()].reindex(f.index) for s in ST}); del A
W['館山か勝浦']=W[['館山','勝浦']].max(axis=1); W['銚子か水戸']=W[['銚子','水戸']].max(axis=1); W['館野か勝浦']=W[['つくば（館野）','勝浦']].max(axis=1); W['4地点の最大']=W[['館山','勝浦','銚子','水戸']].max(axis=1); W['館山・勝浦・銚子の最大']=W[['館山','勝浦','銚子']].max(axis=1)
def auc(a,b): a,b=np.array(a),np.array(b); return ((a[:,None]>b).mean()+.5*(a[:,None]==b).mean())
if __name__=='__main__':
    pd.options.display.width=250; O=[]
    M={k:pd.DataFrame({c:[W[c][a:b].median() for a,b in zip(q.start,q.end)] for c in W}) for k,q in G.items()}
    for c in W: O.append({'地点':c,**{k:f'{v[c].quantile(.05):.1f}/{v[c].median():.1f}' for k,v in M.items()},'AUC良-違':round(auc(M['良47'][c],M['違14'][c]),2),'AUC良-総':round(auc(M['良47'][c],M['総26'][c]),2)})
    print('事例の間の風速の中央値(5%点/中央値)'); print(pd.DataFrame(O).to_string(index=False))
    base=dict(pct=20,L=50,w=2,kat=2,kum=1,s=1,e=1); loose=dict(pct=30,L=30,w=1,kat=0,kum=0,s=2,e=2); O=[]
    for n,p in (('今',base),('全部緩める',loose),('緩める(傾度20%)',{**loose,'pct':20}),('緩める(20%,50km)',{**loose,'pct':20,'L':50}),('緩める(30%,50km)',{**loose,'L':50})):
        E=run(**p)
        for c in ('館山か勝浦','4地点の最大'):
            for th in (0,3,4,5,6):
                if th==0 and c!='館山か勝浦': continue
                e=E[[W[c][a:b].median()>=th for a,b in zip(E.start,E.end)]] if th else E; O.append(dict(条件=n,沿岸=f'{c}>={th}' if th else 'なし',事例=len(e),**{k:hit(e,v) for k,v in G.items()}))
    print(pd.DataFrame(O).to_string(index=False))
