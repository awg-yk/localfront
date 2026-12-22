"""寒気移流・暖気移流の矢印が、地形の下り(山から平野)の向きにそろっているかを確かめる。使い方: PYTHONPATH=2_kanto_front/scripts で scripts から実行、引数 <標高タイル>
標高をならした面(ガウシアン σ km)の下り方向と矢印の向きの角度差を、傾きのある格子(下り 1 km あたり SL m 以上)だけで集計。範囲は事例を選び直した95%。"""
import sys
import numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter
import kanto_grid as K
from kanto_dem import load_dem
from kanto_speed_cells import cell_events
E,sea,px,py=load_dem('../viewer',sys.argv[1]); H=np.nan_to_num(E,nan=0.); mpp=K.KX/(px(141.)-px(140.)); g=cell_events('../data'); rng=np.random.default_rng(0)
g['s']=np.where(g.type=='ret',-1,1); g['ax']=g.ux*g.s; g['ay']=g.uy*g.s
AR={'北西の内陸(36.0N以北, 139.6E以西)':lambda d:(d.lat>=36)&(d.lon<=139.6),'北部の山すそ(36.35N以北, 139.6〜140.4E)':lambda d:(d.lat>=36.35)&(d.lon>139.6)&(d.lon<140.4),'関東の西の山すそ(35.3〜36.0N, 139.4E以西)':lambda d:(d.lat<36)&(d.lat>=35.3)&(d.lon<=139.4)}
for sg in (5,10):
    S=gaussian_filter(H,sg/mpp); gy,gx=np.gradient(S,mpp)     # 行は南向き → 北向きの勾配は -gy
    r,c=py(g.lat.values).astype(int),px(g.lon.values).astype(int); dx,dy=-gx[r,c],gy[r,c]; m=np.hypot(dx,dy); g['sl']=m; g['cos']=(g.ax*dx+g.ay*dy)/np.where(m>0,m,np.nan); g['cse']=(g.ax-g.ay)/np.sqrt(2); g['dse']=(dx-dy)/np.sqrt(2)/np.where(m>0,m,np.nan)
    for nm,f in AR.items():
        for ty in ('ret','adv'):
            q=g[(g.type==ty)&f(g)&(g.sl>=5)]
            if len(q)<20: continue
            e=q.event.unique(); by={k:v for k,v in q.groupby('event').cos}; b=[np.mean(np.concatenate([by[k].values for k in rng.choice(e,len(e))])) for _ in range(1000)]
            print(f'σ{sg}km {nm} {ty}: 格子×事例{len(q)} 事例{len(e)} 下り向き(±90°){(q.cos>0).mean()*100:.0f}% ±45°{(q.cos>.707).mean()*100:.0f}% cos平均{q.cos.mean():.2f}[{np.percentile(b,2.5):.2f},{np.percentile(b,97.5):.2f}] 南東向きとのcos{q.cse.mean():.2f}')
