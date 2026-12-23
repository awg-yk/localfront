"""kanto_middle_line.py の「真ん中の線」を、上空などの条件を満たす全時刻で引く(事例を数えるため)。base = もとにする風の等値線の部分の長さ(km)、ang = 気温と風の傾きの向きの違いの上限(度)
出力の列は kanto_contour_front_events.py と合わせる(lev に base、pct に ang を入れる)
使い方: PYTHONPATH=.:<このフォルダ> python3 kanto_middle_line_all.py <hourly.pkl> <stations.csv> <data> <出力 csv.gz>"""
import sys
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_front_line_mid as FL, kanto_middle_line as MD
def one(t):
    F, V, U = MD.grids(t); o = []
    if np.isnan(F).all() or not (K.gradients(F)[0] >= MD.THR).any(): return o
    L = FL.lines(F, V, U, MD.THR, 30, check=False); fs = {}
    for base in (30, 50):
        for ang in (90, 60):
            seen = []
            for m in L:
                if m['len'] < base: continue
                W = V if m['ty'] == '南' else -U; f = fs.get(m['ty']) or fs.setdefault(m['ty'], MD.fields(F, W))
                for p in MD.middle(F, W, m, MD.THR, ang, f=f):
                    if any(k == m['ty'] and (cKDTree(q).query(p)[0] < 5).mean() > .5 for k, q in seen): continue
                    seen.append((m['ty'], p)); r = p[:, ::-1]; la, lo = p[:, 1] / K.KY + 36, p[:, 0] / K.KX + 140; o.append((t, m['ty'], base, ang, FL.length(p), f['G'](r).mean(), f['nx'](r).mean(), f['ny'](r).mean(), ((la < 35.55) & (lo > 139.8)).mean(), la.mean(), lo.mean()))
    return o
if __name__ == '__main__':
    MD.setup(*sys.argv[1:4])
    from kanto_profile_runs import flags; from kanto_profile_events import shape_ok
    f = flags(sys.argv[3]); H = list(f.index[shape_ok(f, '東').values])
    with Pool(4) as p: R = pd.DataFrame([r for o in p.imap(one, H, chunksize=50) for r in o], columns='t ty lev pct len G nx ny boso lat lon'.split())
    R.round(3).to_csv(sys.argv[4], index=False); print('時刻', len(H), '線', R.groupby(['lev', 'pct']).size().to_dict())
