"""上下の風の形(①②③)を満たす時刻だけ、温度傾度のしきい値を緩めて前線の線を引き直す。
  ① 勝浦の上空600〜1500 m の平均の南風 ≥ 2 m/s(銚子の東風成分が 3 m/s 以上の時刻は問わない)  ② 熊谷の地上が南風でない(v < 1 m/s)  ③ 熊谷の上空900〜2700 m のどこかで南風 ≥ 1 m/s 
  計算する時刻は、強さを後で変えられるように広めにとる(① どこかで ≥ 2、または銚子の東風成分 ≥ 3、② < 2、③ ≥ 0。上空の観測がない時刻も入れる)
しきい値 = 11〜3月の全格子・全時刻の上位 10・20・30・40%。30 km 以上の線を残す。
出力: <data>/profile_runs.csv.gz(線ごと: 時刻、しきい値、長さ、傾度、dv、de、位置、wv = 暖かい側の南風成分、nx・ny = 暖かい側を向く法線の平均)、profile_runs_cells.npz
使い方: python3 kanto_profile_runs.py <hourly.pkl> <stations.csv> <data>"""
import sys, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd
import kanto_grid as K
from kanto_common import load_stations
PCT = (10, 20, 30, 40)
SEA_S, SEA_E = 3, 3   # 暖気側の海岸の風(m/s): 南の型 = 館山か勝浦の風速、東の型 = 銚子の東風成分(2026-12-23)


def threshold(D, pct=20):
    """11〜3月の全格子・全時刻の温度傾度の上位 pct% の値(℃/100 km)"""
    h = np.load(f'{D}/nm_grad_hist.npz'); a, b = h['hist'], h['bins']; a = a.sum(0) if a.ndim > 1 else a; return float(b[np.searchsorted(np.cumsum(a) / a.sum(), 1 - pct / 100)])


def flags(D): return flags_of(pd.read_csv(f'{D}/profile_hourly.csv.gz', index_col=0, parse_dates=True))


def cold_layer(P):
    """熊谷の寒気の層 = 下(300 m)から続く北風の層。dep = 層の上端の高さ(m、なければ0、10高度のうち観測が4未満なら欠測)、cu = 層の中の東西の風の平均(正 = 西風、つまり北西寄り。負 = 北東寄り)"""
    Z = np.arange(300, 3001, 300); U, V = (P[[f'kum_{c}{z}' for z in Z]].values for c in 'uv'); dep = np.full(len(P), np.nan); cu = dep.copy()
    for i in range(len(P)):
        ok = np.isfinite(V[i]); d = -1
        if ok.sum() < 4: continue
        for k in np.flatnonzero(ok):
            if V[i, k] >= 0: break
            d = k
        dep[i] = 0 if d < 0 else Z[d]
        if d >= 0: cu[i] = U[i, :d + 1][ok[:d + 1]].mean()
    return dep, cu


def turning(P):
    """熊谷の300〜3000 m の風向の回り(°)。風速 2 m/s 以上の高度だけで、隣り合う高度の風向の差を下から足す。正 = 時計回り(暖気移流)、負 = 反時計回り(寒気移流)。3高度未満なら欠測"""
    U, V = (P[[f'kum_{c}{z}' for z in range(300, 3001, 300)]].values for c in 'uv'); a = np.where(np.hypot(U, V) >= 2, np.degrees(np.arctan2(-U, -V)) % 360, np.nan); o = np.full(len(P), np.nan)
    for i in range(len(P)):
        q = a[i, np.isfinite(a[i])]
        if len(q) >= 3: o[i] = ((np.diff(q) + 180) % 360 - 180).sum()
    return o


def flags_of(P):
    """sea_s = 南の型(館山か勝浦が SEA_S m/s 以上で、北寄りの風でない)の時刻、sea_e = 銚子の東風成分(m/s)"""
    dep, cu = cold_layer(P)
    mx = lambda s, a, b: P[[f'{s}_v{z}' for z in range(a, b + 1, 300)]].max(axis=1)
    return pd.DataFrame(dict(kat=mx('kat', 600, 1500), katm=P[[f'kat_v{z}' for z in range(600, 1501, 300)]].mean(axis=1), kat_low=P[['kat_v600', 'kat_v900']].mean(axis=1), kum=mx('kum', 900, 2700), kum_low=P[['kum_v300', 'kum_v600']].mean(axis=1), sfc=P.sfc_v, sfcu=P.sfc_u, dep=dep, cu=cu, turn=turning(P), sea_e=-P.cho_u, sea_s=((P.tat_ws >= SEA_S) & (P.tat_v >= 0)) | ((P.ktu_ws >= SEA_S) & (P.ktu_v >= 0))))


def one(i):
    F = K.interp(xy, T[i], mask); V = K.interp(xy, Vs[i], mask); U = K.interp(xy, Us[i], mask); G, TFP, nx, ny = K.gradients(F); out = []
    for p, th in zip(PCT, THR):
        for r in K.front_runs(G, TFP, nx, ny, V, th, 30, U=U):
            c = np.unique(np.round((r['xy'][:, 1] - K.GY[0, 0]) / K.DY).astype(int) * K.GX.shape[1] + np.round((r['xy'][:, 0] - K.GX[0, 0]) / K.DX).astype(int)); out.append((H[i], p, r['len_km'], r['G_mean'], r['dv'], r['de'], r['conv'], r['lat'], r['lon'], r['wv'], r['nx'], r['ny'], c))
    return out


if __name__ == '__main__':
    HP, SPT, D = sys.argv[1:4]; f = flags(D); H = f.index[((f.kat >= 2) | f.kat.isna() | (f.sea_e >= SEA_E)) & ((f.kum >= 0) | f.kum.isna()) & ~(f.sfc >= 2)]; print('風の形を満たす時刻', len(H), '/', len(f))
    A = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in A]; xy = K.station_xy(S, N); mask = K.make_mask(xy); g = lambda k: np.array([A[n][k][~A[n].index.duplicated()].reindex(H).values for n in N]).T; T, ws, wd = g('temp'), g('ws'), np.radians(g('wd'))
    Vs, Us = np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd)); del A
    THR = [threshold(D, p) for p in PCT]; print('しきい値', dict(zip(PCT, np.round(THR, 1))))
    with Pool(4) as p: R = [x for r in p.imap(one, range(len(H)), chunksize=32) for x in r]
    d = pd.DataFrame([x[:12] for x in R], columns=['t', 'pct', 'len', 'G', 'dv', 'de', 'conv', 'lat', 'lon', 'wv', 'nx', 'ny']); d.round(3).to_csv(f'{D}/profile_runs.csv.gz', index=False); np.savez_compressed(f'{D}/profile_runs_cells.npz', n=[len(x[12]) for x in R], cells=np.concatenate([x[12] for x in R]).astype(np.int32)); print(len(d), d.groupby('pct').size().to_dict())
