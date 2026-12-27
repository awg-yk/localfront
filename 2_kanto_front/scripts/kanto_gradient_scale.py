"""前線の温度勾配が、測る間隔でどれだけ小さく出るかを調べる(2026-12-27)。定義(AMS Glossary)の約5〜10℃/10 km と、検出のしきい値(上位20% = 13.0℃/100 km、約5 km 格子に補間した値)を比べるため。検出の条件には使わない。
A 理想の前線: 気温が一定の寒気側と暖気側の間で、10 km の幅で DT ℃ 変わる真っすぐな前線を、向きと位置を変えて関東に置き、アメダス60地点の値だけを取り出して、検出と同じ補間をする。前線の上(60 km 以上が補間の範囲に入るもの)の温度傾度の平均を求める
B 実際の前線: 検出した線の両側1〜NEAR km にある大気汚染の測定局(アメダスと別の観測、標高200 m以下)の気温差を、線に直角な距離の差で割る。線に沿って WIN km ごとの窓で、両側に2局以上あるとき。局ごとの癖(事例でない時刻の、補間したアメダスとの差の中央値)を引く。同じ局の場所で、補間したアメダスの気温からも同じ計算をして比べる
  比べる相手(前線でない所): 線を寒気側へ25 km ずらして同じ計算
使い方: python3 kanto_gradient_scale.py <hourly.pkl> <地点.csv> <data> <event_exclusions.csv> <出力.csv> <aeros_load の出力.pkl ...>"""
import sys, pickle
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.interpolate import RegularGridInterpolator as RI
import kanto_grid as K, kanto_front_line as FL
from kanto_common import load_stations
NEAR, WIN, THR = 8, 20, 13.0
AX = (K.GY[:, 0], K.GX[0])


def ideal(DT, W=10):
    o = []
    for a in np.radians(np.arange(0, 180, 15)):
        n = np.array([np.cos(a), np.sin(a)])
        for c in np.arange(-90, 91, 6):
            s = xy @ n - c; F = K.interp(xy, 5 + DT * np.clip(s / W + .5, 0, 1), mask); G = K.gradients(F)[0]; l = np.arange(-150, 150, 2.5); p = c * n + l[:, None] * np.array([-n[1], n[0]]); g = RI(AX, G, bounds_error=False)(p[:, ::-1]); g = g[np.isfinite(g)]
            if len(g) * 2.5 >= 60 and min((s > 10).sum(), (s < -10).sum()) >= 8: o.append((g.mean(), g.max()))
    return np.array(o)


def fields(t): return [K.interp(xy, q.loc[t].values.astype(float), mask) for q in (AT, AV, AU)]


def win(L, p, T1, T2, sh):
    """線 L ごとに窓の気温差 [℃/10 km]: 測定局 T1、補間したアメダス T2"""
    o = []
    for m in L:
        q = m['xy'] - sh * m['wn']; n = m['wn']; s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; d = np.hypot(p[:, None, 0] - q[None, :, 0], p[:, None, 1] - q[None, :, 1]); j = d.argmin(1); r = d.min(1) * np.sign(((p - q[j]) * n[j]).sum(1)); ok = (j > 1) & (j < len(q) - 2) & np.isfinite(T1) & np.isfinite(T2)
        for a in np.arange(0, s[-1], WIN):
            z = ok & (s[j] >= a) & (s[j] < a + WIN); w, c = z & (r >= 1) & (r <= NEAR), z & (r <= -1) & (r >= -NEAR)
            if w.sum() >= 2 and c.sum() >= 2: x = r[w].mean() - r[c].mean(); o.append(((T1[w].mean() - T1[c].mean()) / x * 10, (T2[w].mean() - T2[c].mean()) / x * 10, x))
    return o


def year(ap):
    Q = pd.read_pickle(ap); S = Q['st']; S = S[S.alt.fillna(0) <= 200]; X = Q['TEMP']; X = ((X + X.shift(-1)) / 2)[[c for c in X.columns if c in S.index and np.isfinite(S.lat[c])]]; p = np.c_[(S.lon[X.columns] - 140) * K.KX, (S.lat[X.columns] - 36) * K.KY]; at = lambda F: RI(AX, F, bounds_error=False)(p[:, ::-1]); y = X.index[0].year
    ev = E[(E.start >= f'{y}-11-01') & (E.start < f'{y + 1}-04-01')]; I = pd.date_range(f'{y}-11-01', f'{y + 1}-03-31 23:00', freq='h').intersection(X.index); on = np.zeros(len(I), bool)
    for e in ev.itertuples(): on |= (I >= e.start) & (I <= e.end)
    R = np.random.default_rng(y).choice(np.flatnonzero(~on), 250, replace=False); b = np.nanmedian([X.loc[I[k]].values.astype(float) - at(fields(I[k])[0]) for k in R], axis=0); o = []
    for e in ev.itertuples():
        for t in pd.date_range(e.start, e.end, freq='h'):
            if t not in X.index or t not in AT.index: continue
            F, V, U = fields(t)
            for sh in (0, 25):
                for z in win(FL.lines(F, V, U, [THR]), p, X.loc[t].values.astype(float) - b, at(F), sh): o.append((e.event, t, sh, *z))
    return o


if __name__ == '__main__':
    A = pickle.load(open(sys.argv[1], 'rb')); S0 = load_stations(sys.argv[2]); names = [n for n in S0 if n in A]; xy = K.station_xy(S0, names); mask = K.make_mask(xy); E = pd.read_csv(sys.argv[4], parse_dates=['start', 'end']); E = E[(E.event <= 300) & E.excluded.isna()]
    g = lambda c: pd.DataFrame({n: A[n][~A[n].index.duplicated()][c]['2009-10-31':'2025-04-02'] for n in names}); AT, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); del A; AV, AU = (-ws * f(wd) for f in (np.cos, np.sin)); AV, AU = AV.mask(ws == 0, 0.0), AU.mask(ws == 0, 0.0)
    for d in (5, 10): r = ideal(d); print(f'A 理想の前線 {d}℃/10 km: 位置と向き {len(r)}通り  線の平均 [℃/100 km] 中央値 {np.median(r[:, 0]):.0f} (10〜90% {np.percentile(r[:, 0], 10):.0f}〜{np.percentile(r[:, 0], 90):.0f})  最大の中央値 {np.median(r[:, 1]):.0f}  しきい値13以上 {np.mean(r[:, 0] >= 13) * 100:.0f}%', flush=True)
    with Pool(3) as pool: B = pd.DataFrame(sum(pool.map(year, sys.argv[6:], chunksize=1), []), columns='event t shift aeros amedas dist'.split())
    B.to_csv(sys.argv[5], index=False)
    for sh, b in B.groupby('shift'):
        h = b.groupby(['event', 't'])[['aeros', 'amedas']].median(); e = b.groupby('event')[['aeros', 'amedas']].median(); m = b.groupby('event').aeros.max(); print(f'B ずらし {sh} km: 窓 {len(b)} 時刻 {len(h)} 事例 {len(e)} 幅 {b.dist.median():.1f} km  測定局 中央値 {b.aeros.median():.2f} ℃/10 km、アメダスの補間 {b.amedas.median():.2f}  事例の中央値 {e.median().round(2).to_dict()}  測定局の上位10% {b.aeros.quantile(.9):.2f}  5以上の窓 {(b.aeros >= 5).mean() * 100:.0f}%  事例の最大の中央値 {m.median():.2f}、5以上の事例 {(m >= 5).sum()}')
