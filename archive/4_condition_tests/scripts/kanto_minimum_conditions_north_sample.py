import sys; sys.path[:0]=['.','/tmp/claude-0/s/873428040939/scratchpad/min']
from north import *
NF=pd.read_pickle(SP+'/min/northflag.pkl'); Ea=run3(KU); E=run3(KU|NF); n=E[[not ov(Ea,a,b) for a,b in zip(E.start,E.end)]].reset_index(drop=True); n.insert(0,'group','熊谷の北'); n.insert(0,'id',range(1121,1121+len(n))); n['north_hours']=[';'.join(f'{t:%d %H}' for t in NF[a:b].index[NF[a:b]]) for a,b in zip(n.start,n.end)]; n.to_csv(D+'/trial/north_sample.csv',index=False); print(n.to_string())
