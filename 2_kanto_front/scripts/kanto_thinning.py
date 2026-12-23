"""先生の助言①: 観測点を抜いて前線を検出し直し、事例と地図の分布が変わらないかを調べる(16冬、11〜3月)。

【検出】 今の方法と同じ(kanto_grid.py): 補間 → 温度傾度 → TFP=0 の線、しきい値以上が 50 km 以上、
        風の差(南風成分か東風成分)2 m/s 以上、6時間以上。
  補間(薄板スプライン)は観測値の足し合わせで書けるので、地点の組ごとに重みの行列を1回だけ作って速くする(結果は kanto_grid.interp と同じ)。
  温度傾度のしきい値は 21.6 ℃/100 km に固定(同じ強さの前線で比べる)。上位5%を選び直した場合も計算する。
【抜き方】 主観が入らないように、規則で決める。密度 = 最寄りの3地点までの平均距離。
  dense   … 密度が高い(距離が短い)順に6地点
  sparse  … 密度が低い(距離が長い)順に6地点(観測網の端の地点が多く、調べられる範囲も狭くなる)
  sparse_in … 観測網の外周(凸包)の地点を除いて、密度が低い順に6地点
  random  … 60地点から無作為に6地点、20通り(乱数の種 = 1〜20)
【比べる量】 事例数、今の226事例のうち時間が重なる事例の割合、0.05°セルごとの事例数の地図の相関(両方で調べられるセル)、
        一番多いセルの位置、北緯35.8°より南の割合。
出力: <data>/thinning/maps.npz(組ごとの事例数の地図)、thinning_sets.csv、thinning_events.csv
使い方: python3 kanto_thinning.py <hourly.pkl> <stations.csv> <data> [組の名前 ...]   (名前を省くとすべて。base だけなら再現の確認)
"""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ[v] = '1'
import sys, pickle, warnings
import numpy as np, pandas as pd, contourpy
from multiprocessing import Pool
from scipy.interpolate import RBFInterpolator
from scipy.spatial import ConvexHull
import kanto_grid as K
from kanto_common import load_stations
from kanto_grid_cells import event_spans
from kanto_grid_cells_count import cells_of, NX, NY
warnings.filterwarnings('ignore')
MONTHS = (11, 12, 1, 2, 3); NSET = 6; L_MIN = 50.0; MIN_H = 6
YA, XA = K.GY[:, 0], K.GX[0]


def sets(S):
    names = list(S); xy = K.station_xy(S, names)
    d = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1)); np.fill_diagonal(d, np.inf)
    dens = np.sort(d, 1)[:, :3].mean(1); o = np.argsort(dens); hull = set(ConvexHull(xy).vertices)
    out = {'base': [], 'dense': [names[i] for i in o[:NSET]], 'sparse': [names[i] for i in o[::-1][:NSET]],
           'sparse_in': [names[i] for i in o[::-1] if i not in hull][:NSET]}
    for s in range(1, 21):
        out[f'random{s:02d}'] = [names[i] for i in sorted(np.random.default_rng(s).choice(len(names), NSET, replace=False))]
    return out, dict(zip(names, dens))


class Interp:
    """地点の組と欠測の形ごとに重みの行列を1回だけ作る補間。"""
    def __init__(self, xy, mask):
        self.xy, self.mask, self.q, self.W = xy, mask, np.c_[K.GX[mask], K.GY[mask]], {}

    def weights(self, ok):
        k = ok.tobytes()
        if k not in self.W:
            n = int(ok.sum())
            self.W[k] = RBFInterpolator(self.xy[ok], np.eye(n), kernel='thin_plate_spline', smoothing=K.SMOOTH)(self.q) if n >= 20 else None
        return self.W[k]

    def __call__(self, V):
        """V [時刻, 地点] → [時刻, NY, NX]"""
        out = np.full((len(V),) + self.mask.shape, np.nan); OK = np.isfinite(V); fl = np.full((len(V), len(self.q)), np.nan)
        u, inv = np.unique(OK, axis=0, return_inverse=True); inv = inv.ravel()
        for i, ok in enumerate(u):
            W = self.weights(ok)
            if W is not None: r = np.flatnonzero(inv == i); fl[r] = V[np.ix_(r, ok)] @ W.T
        out[:, self.mask] = fl
        return out


def bil(a, fill):
    """等間隔の格子 a の双線形補間(RegularGridInterpolator と同じ値)。点は (x, y) [km]、格子の外は fill。"""
    def g(p):
        fx = (p[:, 0] - XA[0]) / K.DX; fy = (p[:, 1] - YA[0]) / K.DY
        ok = (fx >= -1e-9) & (fx <= NX - 1 + 1e-9) & (fy >= -1e-9) & (fy <= NY - 1 + 1e-9)
        i = np.clip(np.floor(fy).astype(int), 0, NY - 2); j = np.clip(np.floor(fx).astype(int), 0, NX - 2); u = fx - j; v = fy - i
        r = a[i, j] * (1 - u) * (1 - v) + a[i, j + 1] * u * (1 - v) + a[i + 1, j] * (1 - u) * v + a[i + 1, j + 1] * u * v
        return np.where(ok, r, fill)
    return g


def lines(G, TFP, nx, ny, V, U, thr):
    """kanto_grid.front_runs と同じ線の選び方(風の条件まで)。通ったセルの集合を返す。"""
    z = np.ma.masked_invalid(TFP); c = set()
    gi = bil(np.nan_to_num(G, nan=-1), -1); rest = None
    for v in contourpy.contour_generator(XA, YA, z, name='mpl2014', corner_mask=True, line_type='SeparateCode').lines(0.0)[0]:
        if len(v) < 2: continue
        on = np.r_[False, gi(v) >= thr, False].astype(int); e = np.flatnonzero(np.diff(on))
        for i, j in zip(e[::2], e[1::2]):
            p = v[i:j]
            if len(p) < 2 or np.hypot(*np.diff(p, axis=0).T).sum() < L_MIN: continue
            if rest is None: rest = [bil(V, np.nan), bil(U, np.nan), bil(np.nan_to_num(nx), 0), bil(np.nan_to_num(ny), 0)]
            vi, ui, nxi, nyi = rest; n = np.c_[nxi(p), nyi(p)]; a, b = p + 15 * n, p - 15 * n
            if K.wind_ok(dict(dv=np.nanmean(vi(a) - vi(b)), de=np.nanmean(ui(b) - ui(a)), wu=np.nanmean(ui(a)), wv=np.nanmean(vi(a)), nx=n[:, 0].mean(), ny=n[:, 1].mean())): c |= cells_of(p)
    return c


BINS = np.arange(0, 200.01, 0.1)


def job(a):
    """1つの組 × 1冬。thr=None なら温度傾度の分布だけを返す。"""
    key, y, thr = a
    names = [n for n in S if n in A and n not in SETS[key]]; xy = K.station_xy(S, names); mask = K.make_mask(xy); I = Interp(xy, mask)
    col = [ALL.index(n) for n in names]; t, T, V, U = DATA[y]
    F = I(T[:, col]); gy, gx = np.gradient(F, K.DY, K.DX, axis=(1, 2)); G = np.hypot(gx, gy) * 100
    if thr is None: return key, y, np.histogram(G[np.isfinite(G)], BINS)[0]
    h = np.flatnonzero(np.nanmax(np.where(np.isfinite(G), G, -1), axis=(1, 2)) >= thr)
    Vg, Ug = I(V[h][:, col]), I(U[h][:, col]); C = [set() for _ in t]
    for m, i in enumerate(h):
        g, tfp, nx, ny = K.gradients(F[i]); C[i] = lines(g, tfp, nx, ny, Vg[m], Ug[m], thr)
    ev, mp, hr = [], np.zeros((NY, NX), int), np.zeros((NY, NX), int); at = {x: i for i, x in enumerate(t)}
    for s, e in event_spans(pd.Series([bool(c) for c in C], index=t), MIN_H):
        c = set()
        for x in pd.date_range(s, e, freq='h'):
            if x in at:
                c |= C[at[x]]
                for q in C[at[x]]: hr[q] += 1
        for q in c: mp[q] += 1
        ev.append((s, e))
    return key, y, ev, mp, hr, mask


A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); D = sys.argv[3]; SETS, DENS = sets(S)
ALL = [n for n in S if n in A]; DATA = {}
for y_ in range(2009, 2025):
    ix = pd.date_range(f'{y_}-11-01 01:00', f'{y_ + 1}-04-01 00:00', freq='h'); ix = ix[ix.month.isin(MONTHS)]
    g_ = lambda c: np.column_stack([A[n][c].reindex(ix).values.astype(float) for n in ALL])
    ws, wd = g_('ws'), np.radians(g_('wd')); v_, u_ = -ws * np.cos(wd), -ws * np.sin(wd); v_[ws == 0] = 0; u_[ws == 0] = 0
    DATA[y_] = (ix, g_('temp'), v_, u_)
del A; A = set(ALL)

if __name__ == '__main__':
    THR = float(np.load(f'{D}/nm_runs.npz')['thrs'][1]); keys = sys.argv[4:] or list(SETS); os.makedirs(f'{D}/thinning', exist_ok=True)
    with Pool(4) as p:
        H = {}
        for k, y, h in p.imap_unordered(job, [(k, y, None) for k in keys for y in range(2009, 2025)]): H[k] = H.get(k, 0) + h
        top5 = {k: float(BINS[np.searchsorted(np.cumsum(h) / h.sum(), 0.95)]) for k, h in H.items()}
        tasks = [(k, y, th) for k in keys for th in ([THR] if k == 'base' else [THR, top5[k]]) for y in range(2009, 2025)]
        ev, mp, hr, ms = {}, {}, {}, {}
        for a, r in zip(tasks, p.imap(job, tasks)):
            q = (a[0], 'fixed' if a[2] == THR else 'top5'); ev.setdefault(q, []).extend(r[2]); mp[q] = mp.get(q, 0) + r[3]; hr[q] = hr.get(q, 0) + r[4]; ms[a[0]] = r[5]
    E = pd.DataFrame([(k, m, s, e) for (k, m), v in ev.items() for s, e in v], columns=['set', 'thr', 'start', 'end'])
    E.to_csv(f'{D}/thinning/thinning_events{"" if len(keys) > 1 else "_" + keys[0]}.csv', index=False)
    print({k: round(v, 1) for k, v in top5.items()}); print(E.groupby(['set', 'thr']).size().to_string())
    if len(keys) > 1:
        pd.DataFrame([dict(set=k, thr_top5=top5[k], removed='、'.join(SETS[k])) for k in keys]).to_csv(f'{D}/thinning/thinning_sets.csv', index=False)
        np.savez_compressed(f'{D}/thinning/maps.npz', **{f'{k}|{m}': v for (k, m), v in mp.items()}, **{f'{k}|{m}|hours': v for (k, m), v in hr.items()}, **{f'{k}|mask': v for k, v in ms.items()})
