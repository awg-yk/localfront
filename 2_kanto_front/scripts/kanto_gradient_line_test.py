"""試し(2026-12-29、ユーザーの案。採用はしていない): 沿岸前線の定義に沿って、
  気温: 温度傾度(ならした気温 10 km)が、線を横切る向きに極大になる所に線を引く。thr(℃/100 km)以上が50 km以上(20 kmまでの途切れは可)、5 ℃以上の隣どうしの2地点の組と1つ以上交わる
  風: その線をはさんで、低気圧性の風の変化があるかを確かめる。線の両側15 km の、ならした風の平均どうしを比べる。cyd = 風向だけの変わり方(単位ベクトルの、線に平行な成分の差。低気圧性が正)。cyc = 速さ込みの差(暖気側の風が強いCAD型で打ち消されるので使わない)
F(前線形成関数)は選ぶのに使わない(ff は比べるために記録するだけ)。
使い方: python3 kanto_gradient_line_test.py <hourly.pkl> <地点.csv> <data> <出力.pkl> [何時刻おき]"""
import sys, pickle, time
from multiprocessing import Pool
import numpy as np, pandas as pd
import kanto_profile_runs as PR, kanto_front_line as FL, kanto_grid as K, kanto_strong_lines as SL
from scipy.interpolate import RegularGridInterpolator as RI
from kanto_common import load_stations
SIDE = 30.0


def ridge(p):
    """0 の線が、温度傾度が ∇T の向きに極大になる所"""
    Ty, Tx = np.gradient(p['T'], K.DY, K.DX); s = np.hypot(Tx, Ty); gy, gx = np.gradient(s, K.DY, K.DX); return -(gx * Tx + gy * Ty) / np.maximum(s, 1e-6)


def sides_wind(p, q, n):
    """線の両側 ±SIDE/2 km の、ならした風の平均: (寒気側の、集まる向き・線に平行な向き, 暖気側の同じもの)[m/s]。n = 暖かい側への単位ベクトル、平行な向き = n を左へ90度回した向き(暖気側が南なら東)"""
    o = []
    for k in (-1, 1): r = (q + k * SIDE / 2 * n)[:, ::-1]; v, u = p['fv'].W_(r), -p['fu'].W_(r); o += [np.nanmean(u * n[:, 0] + v * n[:, 1]), np.nanmean(-u * n[:, 1] + v * n[:, 0])]
    return [float(x) for x in o]


def turn(w):
    """寒気側から暖気側への変わり方(低気圧性が正)。返り値 (速さ込みの差 m/s、風向だけの差 = 単位ベクトルの差 −2〜2、風向の変わる角度 °)"""
    a, b = np.array(w[:2]), np.array(w[2:]); A, B = (x / max(np.hypot(*x), 1e-6) for x in (a, b)); return float(b[1] - a[1]), float(B[1] - A[1]), float(np.degrees(np.arccos(np.clip(A @ B, -1, 1))))


def lines(p, thr, lmin=50):
    f0, i0 = FL.FMIN, FL.is_line; FL.FMIN, FL.is_line = -1e9, lambda r: True
    try: L = FL.trace(p, ridge(p), thr, lmin, '南東', True)
    finally: FL.FMIN, FL.is_line = f0, i0
    o = []
    for m in L: q = np.c_[FL.along(m['xy'][:, 0], FL.SIG / FL.STEP), FL.along(m['xy'][:, 1], FL.SIG / FL.STEP)]; q = FL.resample(q); n = FL.normal(q, m['xy'], m['wn']); w = sides_wind(p, q, n); c, d, a = turn(w); o.append(dict(m, xy=q, wn=n, len=FL.length(q), cyc=c, cyd=d, ang=a, conv=w[0] - w[2], wind=w))
    return o


def setup(HP, SPT, IX):
    P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; g = lambda k: np.array([P[n][k][~P[n].index.duplicated()].reindex(IX).values for n in N], np.float32).T; T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); xy = K.station_xy(S, N); A, B = np.triu_indices(len(N), 1); k = SL.neighbours(xy)
    return dict(N=N, S=S, xy=xy, T=T, V=np.where(ws == 0, 0, -ws * np.cos(wd)), U=np.where(ws == 0, 0, -ws * np.sin(wd)), A=A[k], B=B[k], DS=np.hypot(*(xy[A[k]] - xy[B[k]]).T), mask=K.make_mask(xy))


def prep(F):
    p = FL.prepare(*F)
    for k in ('fv', 'fu'): p[k].W_ = RI(FL.AX, p[k].W, bounds_error=False)     # 風の値(Field は傾きだけを持つ)
    return p


def field(G, i): return [K.interp(G['xy'], G[k][i], G['mask']) for k in 'TVU']
def pairs(G, i, m): s = SL.sides(G['xy'], G['A'], G['B'], m); d = (G['T'][i][G['A']] - G['T'][i][G['B']]) * s / np.minimum(G['DS'], 10) * 10; return d[(s != 0) & np.isfinite(d)].round(3)


def one(i):
    F = field(G, i); o = []
    if np.isnan(F[0]).all() or np.isnan(F[1]).all(): return o
    p = prep(F)
    for thr in (0.0,):
        for m in lines(p, thr):
            d = pairs(G, i, m)
            if len(d): o.append(dict(thr=thr, q=m['xy'][::2].astype(np.float32), w=m['G'] * m['len'], n5=int((d >= SL.T_MIN).sum()), pairs=len(d), dt=float(np.median(d)), c1=float(d.max()), **{k: m[k] for k in ('G', 'len', 'ff', 'cyc', 'cyd', 'ang', 'conv', 'wind', 'lat', 'lon', 'nx', 'ny')}))
    return o


if __name__ == '__main__':
    HP, SPT, D, OUT = sys.argv[1:5]; f = PR.flags(D); H = f.index; I = np.flatnonzero((f.sea_cho | f.sea_tat).values)[::int(sys.argv[5]) if len(sys.argv) > 5 else 1]; G = setup(HP, SPT, H); t0 = time.time()
    with Pool(4) as p: R = p.map(one, I, chunksize=16)
    C = [[] for _ in H]
    for i, r in zip(I, R): C[i] = r
    pickle.dump(C, open(OUT, 'wb')); Z = pd.DataFrame([{k: v for k, v in m.items() if k != 'q'} for r in R for m in r]); print('時刻', len(I), '秒', round(time.time() - t0))
    for thr in (0.,):
        z = Z[Z.thr == thr]; a, b = z[z.n5 > 0], z[z.n5 == 0]
        for nm, x in (('5 ℃以上の組あり', a), ('なし', b)): print(thr, nm, len(x), 'cyc 10・25・50・75%', np.percentile(x.cyc, [10, 25, 50, 75]).round(1), '正', f'{(x.cyc > 0).mean():.0%}', '風向だけ 正', f'{(x.cyd > 0).mean():.0%}', '集まる 正', f'{(x.conv > 0).mean():.0%}', '風向だけでも集まるでもない', f'{((x.cyd <= 0) & (x.conv <= 0)).mean():.0%}')
