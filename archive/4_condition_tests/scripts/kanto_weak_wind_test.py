"""試し(2026-12-23 ユーザー「寒気側の弱い風は風向が定まらず、1、2 m/s の北風でもそのまま拾うのが、等温線と平行にならない原因では」)。
A 今のまま / B 海からの風と反対向きの成分(南の型の北風、東の型の西風)を0にする / C 風速2 m/s 未満の地点を0にする / D B と C の両方。
246事例の1時間おきの時刻で、風の等値線と前線ラインの形を比べる。先に、前線ラインの両側40 km 以内の地点の風の強さと向きのそろい方を出す。
使い方: PYTHONPATH=.:<このフォルダ> python3 kanto_weak_wind_test.py <hourly.pkl> <stations.csv> <data> <data/trial>"""
import sys
import numpy as np, pandas as pd, contourpy
from multiprocessing import Pool
import kanto_grid as K, kanto_front_line_mid as FL, kanto_middle_line as MD
from kanto_profile_events import is_boso
from scipy.spatial import cKDTree
def one(z):
    t, ty = z; g = lambda k: np.array([MD.A[n][k].get(t, np.nan) for n in MD.names]); T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); V0, U0 = -ws * np.cos(wd), -ws * np.sin(wd); V0[ws == 0] = U0[ws == 0] = 0; F = K.interp(MD.xy, T, MD.mask); o, s = [], []
    for v in 'ABCD':
        V, U = V0.copy(), U0.copy()
        if v in 'CD': V[ws < 2] = U[ws < 2] = 0
        if v in 'BD': V, U = np.where(V < 0, 0, V), np.where(U > 0, 0, U)
        V, U = K.interp(MD.xy, V, MD.mask), K.interp(MD.xy, U, MD.mask)
        for k in ty:
            W = V if k == '南' else -U; f = FL.Field(F, W); fm = MD.fields(F, W); L = [m for m in FL.lines(F, V, U, MD.THR, types=k) if not is_boso(m['xy'])]
            tot = sum(FL.length(p) for p in contourpy.contour_generator(K.GX[0], K.GY[:, 0], np.ma.masked_invalid(W)).lines(1.0)); w = [q for q, _ in FL.wind_lines(f, MD.THR, 50) if not is_boso(q)]
            o.append((t, k, v, 'n', len(L), len(w), tot, sum(map(FL.length, w)), 0, 0)); o += [(t, k, v, '風') + MD.measure(q, fm) for q in w]; o += [(t, k, v, '真ん中') + MD.measure(m['xy'], fm) for m in L]
            if v == 'A':
                for m in L[:1]:
                    d, i = cKDTree(m['xy']).query(MD.xy); D = ((MD.xy - m['xy'][i]) * m['wn'][i]).sum(1); q = (d <= 40) & (np.abs(D) > .8 * d) & np.isfinite(ws)
                    s += [(t, k, D[j], ws[j], V0[j], U0[j]) for j in np.flatnonzero(q)]
    return o, s
if __name__ == '__main__':
    MD.setup(*sys.argv[1:4]); X = pd.read_csv(f'{sys.argv[4]}/speed_spans.csv', parse_dates=['start', 'end']); H = [(t, e.ty) for e in X.itertuples() for t in pd.date_range(e.start, e.end, freq='h')][::3]
    with Pool(4) as p: Q = list(p.imap(one, H, chunksize=10))
    s = pd.DataFrame([r for _, b in Q for r in b], columns='t ty D ws v u'.split()); s['側'] = pd.cut(s.D, [-40, -20, -5, 5, 20, 40]); s['W'] = np.where(s.ty == '南', s.v, -s.u); r = s[s.ws > 0]; r = r.assign(a=r.u / r.ws, b=r.v / r.ws)
    h = r.groupby(['t', 'ty', '側'], observed=True).agg(a=('a', 'mean'), b=('b', 'mean'), n=('a', 'size')); h = h[h.n >= 3]; h['R'] = np.hypot(h.a, h.b); G = s.groupby('側', observed=True)
    print('時刻', len(H)); print(pd.DataFrame({'風速 中央値': G.ws.median(), '2 m/s未満%': G.ws.apply(lambda q: (q < 2).mean() * 100), '風向のそろい方(1 = 全部同じ)': h.groupby('側', observed=True).R.median(), '海からの成分 1以上%': G.W.apply(lambda q: (q >= 1).mean() * 100), '反対向き 1以上%': G.W.apply(lambda q: (q <= -1).mean() * 100)}).round(2).to_string())
    R = pd.DataFrame([r for a, _ in Q for r in a], columns='t ty v k cT cW rT rW bend len'.split()); n = R[R.k == 'n']; print('時刻ごと: 前線ラインのある割合・風1.0の線の全長 km・うち前線の部分 km'); print(n.groupby('v').agg(ある=('cT', lambda q: (q > 0).mean()), 全長=('rT', 'mean'), 前線=('rW', 'mean')).round(2).to_string())
    for k in ('風', '真ん中'): q = R[R.k == k]; g = q.groupby('v'); print(k); print(g[['cT', 'cW', 'rT', 'bend', 'len']].median().round(3).assign(等温線を大きく横切る=g.cT.apply(lambda z: (z > .5).mean()).round(3), 曲がり300超=g.bend.apply(lambda z: (z > 300).mean()).round(3), 線=g.size()).to_string())
