"""試し(2026-12-23 ユーザー「No.6 の2009-12-30 20時は、所沢の南風に引っ張られて前線ラインが北に凸。所沢の南側に滑らかに引くべき」)。
前線ライン Q = WT × (等温線からの距離) + (1 − WT) × (風の等値線からの距離) = 0 の、気温の比重 WT、目印の気温の決め方(T_SIDE)、Q をならす幅(SIG)を変えて比べる(kanto_front_line.py)。
先に比べた結果: T_SIDE = 0 のまま WT だけを0.67〜1にしても、風の補間のなめらかさを10・30にしても、所沢のこぶは残った。
気温が逆側の地点 = ラインから25 km 以内の地点のうち、暖気側にあるのに両側の気温の真ん中より寒い(またはその逆)割合。風が逆側 = 暖気側なのに海からの風が1 m/s 未満(またはその逆)
bump = 前線ラインと、それを40 km の幅でならした線との離れの最大(km)。1地点のこぶを表す。
使い方: PYTHONPATH=.:<このフォルダ> python3 kanto_line_weight_test.py <hourly.pkl> <stations.csv> <data> <data/trial> <図.png>"""
import sys
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.interpolate import RBFInterpolator
import kanto_grid as K, kanto_front_line_mid as FL, kanto_middle_line as MD
from kanto_profile_events import is_boso
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
CASE = [(.5, 20, 10, 20)]   # 気温の比重、T_SIDE、SIG、HOLE
def ip(v, sm):
    k = np.isfinite(v); g = np.full(MD.mask.shape, np.nan); P = np.c_[K.GX[MD.mask], K.GY[MD.mask]]; g[MD.mask] = RBFInterpolator(MD.xy[k], v[k], kernel='thin_plate_spline', smoothing=sm)(P); return g
def raw(t):
    g = lambda k: np.array([MD.A[n][k].get(t, np.nan) for n in MD.names]); ws, wd = g('ws'), np.radians(g('wd')); V, U = -ws * np.cos(wd), -ws * np.sin(wd); V[ws == 0] = U[ws == 0] = 0; return g('temp'), V, U
def bump(q):
    p = FL.resample(q, 2.5); s = 40 / 2.5 / 2.5; e = p[0] + (p[-1] - p[0]) * np.linspace(0, 1, len(p))[:, None]; m = e + gaussian_filter1d(p - e, s, axis=0, mode='nearest'); n = 4; return float(np.hypot(*(p - m).T)[n:-n].max())
def one(z):
    t, ty = z; T, V0, U0 = raw(t); F, V, U = (K.interp(MD.xy, a, MD.mask) for a in (T, V0, U0)); fm = {k: MD.fields(F, V if k == '南' else -U) for k in ty}; o = []
    for wt, ts, sg, ho in CASE:
        FL.WT, FL.T_SIDE, FL.SIG, FL.HOLE = wt, ts, sg, ho; n = 0
        for k in ty:
            w = V0 if k == '南' else -U0
            for m in FL.lines(F, V, U, MD.THR, types=k):
                if is_boso(m['xy']): continue
                n += 1; q = m['xy']; c = cKDTree(q); d, i = c.query(MD.xy); D = ((MD.xy - q[i]) * m['wn'][i]).sum(1); near = (d <= 25) & (np.abs(D) > .8 * d) & np.isfinite(T) & np.isfinite(w); r = lambda s: np.nanmean(fm[k]['T']((q + s * 20 * m['wn'])[:, ::-1])); mid = (r(-1) + r(1)) / 2
                o.append((t, wt, ts, sg, ho) + MD.measure(q, fm[k]) + (bump(q), (near & (D > 0) & (T < mid)).sum() + (near & (D < 0) & (T > mid)).sum(), (near & (D > 0) & (w < 1)).sum() + (near & (D < 0) & (w >= 1)).sum(), near.sum()))
        o.append((t, wt, ts, sg, ho) + (np.nan,) * 6 + (n, 0, 0, 0))
    return o
if __name__ == '__main__':
    MD.setup(*sys.argv[1:4]); F = K.interp(MD.xy, raw(pd.Timestamp('2009-12-30 20:00'))[0], MD.mask); assert np.nanmax(np.abs(ip(raw(pd.Timestamp('2009-12-30 20:00'))[0], 2) - F)) < 1e-6
    X = pd.read_csv(f'{sys.argv[4]}/speed_spans.csv', parse_dates=['start', 'end']); H = [(t, e.ty) for e in X.itertuples() for t in pd.date_range(e.start, e.end, freq='h')][::4]
    with Pool(4) as p: R = pd.DataFrame([r for o in p.imap(one, H, chunksize=10) for r in o], columns='t wt ts sg ho cT cW rT rW bend len bump xT xW nn'.split())
    n = R[R.len.isna()].groupby(['sg', 'ts', 'wt', 'ho']).bump.apply(lambda q: (q > 0).mean()); q = R.dropna(); g = q.groupby(['sg', 'ts', 'wt', 'ho']); print('時刻', len(H)); print(g[['cT', 'cW', 'rT', 'bend', 'len', 'bump']].median().round(2).assign(こぶ8km超=g.bump.apply(lambda z: (z > 8).mean()).round(3), 風を大きく横切る=g.cW.apply(lambda z: (z > .5).mean()).round(3), 曲がり300超=g.bend.apply(lambda z: (z > 300).mean()).round(3), 線=g.size(), ある=n.round(3), 気温が逆側の地点=(g.xT.sum() / g.nn.sum()).round(3), 風が逆側の地点=(g.xW.sum() / g.nn.sum()).round(3)).to_string())
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams['font.family'] = 'IPAGothic'
    C = [('2009-12-30 20', '南', 6), ('2021-11-12 04', '南', 214), ('2013-03-10 09', '南', 77), ('2023-12-21 07', '南', 326), ('2024-02-05 18', '東', 295), ('2019-11-23 07', '東', 176)]; fig, ax = plt.subplots(2, 3, figsize=(17, 12.8)); g = lambda p: (p[:, 0] / K.KX + 140, p[:, 1] / K.KY + 36)
    for a, (t, ty, no) in zip(ax.flat, C):
        t = pd.Timestamp(t + ':00'); T, V0, U0 = raw(t); F, V, U = (K.interp(MD.xy, z, MD.mask) for z in (T, V0, U0)); W = V if ty == '南' else -U
        a.pcolormesh(K.LON, K.LAT, F, cmap='RdYlBu_r', alpha=.4, shading='nearest'); a.contour(K.LON, K.LAT, np.ma.masked_invalid(F), levels=np.arange(-10, 30), colors='#a34700', linewidths=.7); a.contour(K.LON, K.LAT, np.ma.masked_invalid(W), levels=[1], colors='#1b7a3d' if ty == '南' else '#c2185b', linewidths=2)
        x, y = MD.xy[:, 0] / K.KX + 140, MD.xy[:, 1] / K.KY + 36; a.quiver(x, y, U0, V0, scale=120, width=.003); [a.text(i, j, f'{v:.0f}', fontsize=8) for i, j, v in zip(x, y, T) if np.isfinite(v)]
        for (wt, ts, sg, ho), c, lw in (((.5, 0, 0, 0), '#111', 2.2), ((.5, 20, 10, 20), '#e65100', 2.6), ((.67, 20, 10, 20), '#1565c0', 3.5)):
            FL.WT, FL.T_SIDE, FL.SIG, FL.HOLE = wt, ts, sg, ho; L = FL.lines(F, V, U, MD.THR, types=ty); [a.plot(*g(m['xy']), color=c, lw=lw) for m in L]; [a.plot(*g(q), color=c, lw=1) for _, q, _ in FL.ext_lines(L)]
        a.set_title(f'No.{no} {t:%Y-%m-%d %H}時', fontsize=13); a.set_aspect(1 / np.cos(np.radians(36))); a.set_xlim(139.1, 140.95); a.set_ylim(35.0, 36.8); a.axis('off')
    fig.suptitle('黒 = 今 / 橙 = 目印の気温を両側の真ん中に + ならす + 途切れをつなぐ(比重0.5)/ 青 = 同じで気温の比重0.67 / 緑・赤紫 = 風1.0 m/s / 茶 = 気温1℃ごと', fontsize=15); fig.tight_layout(); fig.savefig(sys.argv[5], dpi=100)
