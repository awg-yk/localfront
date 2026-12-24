"""試し(2026-12-24): Hewson (1998, Meteorol. Appl. 5, 37-65) の方法を関東の格子に当てはめ、今の線(前線形成関数の帯の真ん中)と比べる。
線: 気温 T(幅 sig km でならす)の |∇T| について、∂(∇|∇T|)_s/∂s = 0 (式6。s は5点平均の軸)の線 = 温度傾度の大きい帯の暖かい側の縁。
条件: TFP > 0 (式9、K1 = 0)、|∇T| + m χ |∇|∇T|| ≥ しきい値 (式11、m = 1/√2。しきい値は今と同じ 上位20%。「緩」は、線から帯の側へ25 km 以内の、ならす前の温度傾度の最大で判定)、20 km までの途切れはつなぎ、50 km 以上。
速さ: 式13 V·∇|∇T|/|∇|∇T||(冷たい側へ正)。比べる相手は、今の線の1時間の動き(speed_hourly.csv の次の時刻の speed)。V は地上のアメダスの風。
動き: 全地点の気温に0.3 ℃、風に0.7 m/s の誤差を足したとき、線の点のうち10 km を超えて動く割合。
使い方: PYTHONPATH=. python3 kanto_hewson_test.py <hourly.pkl> <stations.csv> <data> <間引き>"""
import sys, pickle
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_front_line as FL
from kanto_common import load_stations
from kanto_profile_runs import threshold
gr = lambda Z: np.gradient(Z, K.DY, K.DX); fi = lambda Z: FL.RI(FL.AX, Z, bounds_error=False)
def mean5(Z): p = np.pad(Z, 1, constant_values=np.nan); return p[1:-1, 1:-1] + p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
def hewson(F, sig, thr, wide=False):
    T = FL.smooth(F, sig); Ty, Tx = gr(T); G = np.hypot(Tx, Ty) * 100; Gy, Gx = gr(G); D = np.hypot(Gx, Gy); b = 2 * np.arctan2(Gy, Gx)
    a = np.arctan2(mean5(D * np.sin(b)), mean5(D * np.cos(b))) / 2; sx, sy = np.cos(a), np.sin(a); xy, xx = gr(Gx); yy, yx = gr(Gy)
    L = sx * sx * xx + sx * sy * (xy + yx) + sy * sy * yy; tfp = -(Gx * Tx + Gy * Ty) / np.maximum(np.hypot(Tx, Ty), 1e-9); abz = G + 5.0 / np.sqrt(2) * D
    f = FL.Field(F, F); h, z = fi(tfp), fi(abz); C = []; ex, ey = fi(Gx / np.maximum(D, 1e-9)), fi(Gy / np.maximum(D, 1e-9))
    if wide: z = lambda r: np.nanmax([np.nan_to_num(f.G(r + d * np.c_[ey(r), ex(r)])) for d in (0, 5, 10, 15, 20, 25)], axis=0)
    for q in FL.contour(L, 0.0, FL.L_MIN, f):
        r = q[:, ::-1]; on = (np.nan_to_num(h(r), nan=-9) > 0) & (np.nan_to_num(z(r)) >= thr); C += [q[i:j] for i, j in FL.spans(FL.bridge(q, on)) if FL.length(q[i:j]) >= FL.L_MIN]
    C.sort(key=lambda q: -FL.length(q)); seen = []; return [q[i:j] for q in C for i, j in FL.apart(q, seen, FL.L_MIN)], (Gx / np.maximum(D, 1e-9), Gy / np.maximum(D, 1e-9))
def bend(q): p = FL.resample(q, 10); a = np.unwrap(np.arctan2(*np.diff(p, axis=0).T[::-1])); return np.degrees(abs(np.diff(a)).sum()) / FL.length(q) * 100
def fields(T, V, U): return [K.interp(xy, q, mask) for q in (T, V, U)]
def one(t):
    g = lambda c: np.array([A[n][c].get(t, np.nan) for n in names]); T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); V = np.where(ws == 0, 0, -ws * np.cos(wd)); U = np.where(ws == 0, 0, -ws * np.sin(wd))
    R = np.random.default_rng([t.year, t.month, t.day, t.hour]); N = len(T); F0 = fields(T, V, U); F1 = fields(T + R.normal(0, .3, N), V + R.normal(0, .7, N), U + R.normal(0, .7, N))
    now = lambda F: FL.lines(*F, THR); M = now(F0); 
    if not M: return []
    P0 = np.concatenate([m['xy'] for m in M]); n0 = np.concatenate([m['wn'] for m in M]); o = []; Vs, Us = FL.smooth(F0[1], 10), FL.smooth(F0[2], 10); v, u = fi(Vs), fi(Us)
    r0 = P0[:, ::-1]; vline = 3.6 * np.nanmean(-(u(r0) * n0[:, 0] + v(r0) * n0[:, 1])); w = P0 + 15 * n0; rw = w[:, ::-1]; vwarm = 3.6 * np.nanmean(-(u(rw) * n0[:, 0] + v(rw) * n0[:, 1]))
    for k, f in (('今の線', lambda F: [m['xy'] for m in now(F)]), ('Hewson 10 km', lambda F: hewson(F[0], 10, THR)[0]), ('Hewson 20 km', lambda F: hewson(F[0], 20, THR)[0]), ('Hewson 10 km 緩', lambda F: hewson(F[0], 10, THR, True)[0]), ('Hewson 20 km 緩', lambda F: hewson(F[0], 20, THR, True)[0])):
        L = f(F0); S = f(F1); d = dict(t=t, k=k, 線あり=bool(L), 本数=len(L), vline=vline, vwarm=vwarm)
        if L:
            P = np.concatenate(L); q, i = cKDTree(P0).query(P); near = q < 40; d.update(長さ=sum(map(FL.length, L)), 曲がり=np.mean([bend(x) for x in L]), 離れ=np.median(q), 暖かい側へ=np.median(((P - P0[i]) * n0[i]).sum(1)[near]) if near.any() else np.nan, 消える=not S, 動く=np.mean(cKDTree(np.concatenate(S)).query(P)[0] > 10) if S else np.nan)
            if k[0] == 'H': ex, ey = map(fi, hewson(F0[0], int(k.split()[1]), THR)[1]); r = P[near][:, ::-1]; d['v13'] = 3.6 * np.nanmean(u(r) * ex(r) + v(r) * ey(r)) if near.any() else np.nan
        o.append(d)
    return o
if __name__ == '__main__':
    A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); D = sys.argv[3]; names = [n for n in S if n in A]
    for n in names: A[n] = A[n][~A[n].index.duplicated()]
    xy = K.station_xy(S, names); mask = K.make_mask(xy); THR = float(threshold(D)); H = pd.read_csv(f'{D}/speed_hourly.csv', parse_dates=['t']); s = H[H.speed.notna()].groupby('t').speed.first(); I = sorted(H[H.state == True].t.unique())[::int(sys.argv[4])]; print('時刻', len(I), 'しきい値', THR, flush=True)
    with get_context('fork').Pool(4) as p: X = pd.DataFrame([d for o in p.imap_unordered(one, [pd.Timestamp(t) for t in I], chunksize=4) for d in o])
    b = X.groupby('k'); Q = b[['線あり', '本数', '長さ', '曲がり', '離れ', '暖かい側へ']].median(); Q['線あり'] = b.線あり.mean() * 100; Q['消える%'] = b.消える.apply(lambda x: x.dropna().astype(float).mean() * 100); Q['10km超動く%'] = b.動く.mean() * 100; print(Q.round(1).to_string())
    X['obs'] = X.t.map(lambda t: s.get(t + pd.Timedelta('1h'), np.nan)); Z = X[X.obs.notna()]
    for k, c in (('今の線', 'vline'), ('今の線', 'vwarm'), ('Hewson 10 km', 'v13'), ('Hewson 20 km', 'v13'), ('Hewson 10 km 緩', 'v13'), ('Hewson 20 km 緩', 'v13')):
        z = Z[(Z.k == k) & Z[c].notna()]; m = z.obs.abs() >= 2; print(k, c, 'n', len(z), '相関', round(z[c].corr(z.obs), 2), '順位相関', round(z[c].corr(z.obs, 'spearman'), 2), '中央値 風', round(z[c].median(), 1), '観測', round(z.obs.median(), 1), '|v|平均', round(z[c].abs().mean(), 1), round(z.obs.abs().mean(), 1), '2 km/h以上動くときの向きの一致%', round((np.sign(z[c][m]) == np.sign(z.obs[m])).mean() * 100))
