"""試し(2026-12-23 ユーザー「等温線と風の等値線のどちらかを大きく横切るのは雑に見える」): 風の等値線と等温線の真ん中を通る線。
  1. 今の前線ライン(海からの風 +1.0 m/s の等値線。kanto_front_line.py)ごとに、線の上の平均気温 T0、気温の傾き gT、風の傾き gW の平均を求める。
  2. Q = (T − T0)/gT + (W − 1.0)/gW。第1項は等温線 T0 からの距離(km)、第2項は風の等値線からの距離(km)なので、Q = 0 の線は2本の真ん中を通る。
  3. Q = 0 の線のうち、温度傾度 上位20%以上、気温と風の傾きの向きの違いが ANG 度以内、元の線の延ばした線から NEAR km 以内の部分が 50 km 以上続くところを残す。
比べる量(線ごと): cT・cW = 等温線・風の等値線を横切る度合い(0 = 平行、1 = 直角)、rT・rW = 線の上の気温(℃)と風(m/s)の幅(5〜95%)、bend = 曲がり(度/100 km)
使い方: PYTHONPATH=. python3 kanto_middle_line.py <hourly.pkl> <stations.csv> <data(しきい値)> <data/trial> <出力 csv.gz>"""
import sys, pickle
import numpy as np, pandas as pd, contourpy
from multiprocessing import Pool
from scipy.interpolate import RegularGridInterpolator as RI
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_front_line_mid as FL
from kanto_common import load_stations
from kanto_profile_events import is_boso
NEAR = 30


def fields(F, W):
    G, _, nx, ny = K.gradients(F); wy, wx = np.gradient(W, K.DY, K.DX); f = lambda a: RI(FL.AX, a, bounds_error=False); return dict(T=f(F), W=f(W), G=f(G), nx=f(nx), ny=f(ny), wx=f(wx), wy=f(wy))


def middle(F, W, m, thr, ang=90, lmin=FL.L_MIN, f=None):
    f = f or fields(F, W); r = m['xy'][:, ::-1]; gT = np.nanmean(f['G'](r)) / 100; gW = np.nanmean(np.hypot(f['wx'](r), f['wy'](r))); Q = (F - np.nanmean(f['T'](r))) / gT + (W - FL.LEV) / gW; tr = cKDTree(m['ext']); o = []
    for p in contourpy.contour_generator(K.GX[0], K.GY[:, 0], np.ma.masked_invalid(Q)).lines(0.):
        if FL.length(p) < lmin: continue
        q = FL.resample(p); r = q[:, ::-1]; x, y, a, b = (f[k](r) for k in ('nx', 'ny', 'wx', 'wy')); c = (x * a + y * b) / np.hypot(a, b); on = (f['G'](r) >= thr) & (c > np.cos(np.radians(ang))) & (tr.query(q)[0] <= NEAR)
        for i, j in FL.spans(on):
            if FL.length(q[i:j]) >= lmin and (m['ty'] == '南' or np.nanmean(x[i:j]) > abs(np.nanmean(y[i:j]))): o.append(q[i:j])
    return o


def measure(p, f):
    q = FL.resample(p); m = (q[1:] + q[:-1]) / 2; d = np.diff(q, axis=0); d /= np.hypot(*d.T)[:, None]; r = m[:, ::-1]; G = f['G'](r) / 100; a, b = f['nx'](r) * G, f['ny'](r) * G; c, e = f['wx'](r), f['wy'](r); X = lambda u, v: float(np.nanmean(np.abs(u * d[:, 0] + v * d[:, 1])) / np.nanmean(np.hypot(u, v))); rg = lambda z: float(np.subtract(*np.nanpercentile(z, [95, 5])))
    z = np.diff(FL.resample(p, 10), axis=0); t = np.degrees(np.arctan2(z[:, 1], z[:, 0])); return X(a, b), X(c, e), rg(f['T'](r)), rg(f['W'](r)), float(np.abs((np.diff(t) + 180) % 360 - 180).sum() / FL.length(p) * 100), FL.length(p)


def grids(t):
    v = lambda k: np.array([A[n][k].get(t, np.nan) for n in names]); ws, wd = v('ws'), np.radians(v('wd')); V, U = -ws * np.cos(wd), -ws * np.sin(wd); V[ws == 0] = U[ws == 0] = 0; return K.interp(xy, v('temp'), mask), K.interp(xy, V, mask), K.interp(xy, U, mask)


def one(x):
    t, ty = x; F, V, U = grids(t); o = []; G, TFP, nx, ny = K.gradients(F); fs = {k: fields(F, V if k == '南' else -U) for k in ty}
    for k in ty: 
        W = V if k == '南' else -U; f = fs[k]
        for r in K.front_runs(G, TFP, nx, ny, V, THR, 50, U=U):
            if (K.south_line if k == '南' else K.east_line)(r) and not is_boso(r['xy']): o.append((t, k, '気温') + measure(r['xy'], f))
        L = [m for m in FL.lines(F, V, U, THR, types=k) if not is_boso(m['xy'])]; seen = {n: [] for n in (90, 60, 45)}
        for m in L:
            o.append((t, k, '風') + measure(m['xy'], f))
            for a in seen:
                for p in middle(F, W, m, THR, a, f=f):
                    if is_boso(p) or any((cKDTree(q).query(p)[0] < 5).mean() > .5 for q in seen[a]): continue
                    seen[a].append(p); o.append((t, k, f'真ん中{a}') + measure(p, f))
    return o


def setup(pk, st, D):
    global A, names, xy, mask, THR
    from kanto_profile_runs import threshold
    A = pickle.load(open(pk, 'rb')); S = load_stations(st); names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy); THR = threshold(D)


if __name__ == '__main__':
    setup(*sys.argv[1:4]); X = pd.read_csv(f'{sys.argv[4]}/speed_spans.csv', parse_dates=['start', 'end']); H = sorted({(t, e.ty) for e in X.itertuples() for t in pd.date_range(e.start, e.end, freq='h')})
    with Pool(4) as p: R = pd.DataFrame([r for o in p.map(one, H, chunksize=20) for r in o], columns='t ty k cT cW rT rW bend len'.split())
    R.to_csv(sys.argv[5], index=False); print('時刻', len(H)); R['worst'] = R[['cT', 'cW']].max(axis=1); g = R.groupby('k'); q = g[['cT', 'cW', 'worst', 'rT', 'rW', 'bend', 'len']].median().round(2); q['どちらかが0.5超'] = g.worst.apply(lambda s: (s > .5).mean()).round(2); q['線'] = g.size(); q['線のある時刻'] = g.t.nunique(); q['曲がり300超'] = g.bend.apply(lambda s: (s > 300).mean()).round(3); print(q.to_string())
