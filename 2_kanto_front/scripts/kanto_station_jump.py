"""前線の両側のアメダスの観測値(補間しない)の気温差を、定義の「10 km で約5〜10℃」と比べる(2026-12-27、ユーザーの考え: 前線帯の幅10 km は地点の間隔 約15 km の中に入るので、両側の地点の差に全部の気温差が入る)。検出の条件には使わない。
気温差 = 線から A〜B km の暖気側の地点の平均 − 寒気側の地点の平均。線に沿って WIN km ごとの窓で、両側に1地点以上あるとき。A = 5 なら、幅10 km の前線帯の外側の地点だけを使うことになる。線の位置だけは補間した場から決めている
比べる相手: 理想の前線(段差5℃・幅10 km)を同じ方法で測った値、線を寒気側へ25 km ずらした所。標高の補正(0.6℃/100 m)をした値も出す
使い方: python3 kanto_station_jump.py <hourly.pkl> <地点.csv> <event_exclusions.csv> <出力.csv>"""
import sys, pickle
import numpy as np, pandas as pd
from multiprocessing import Pool
import kanto_grid as K, kanto_front_line as FL
from kanto_common import load_stations
WIN = 30; AB = [(5, 15), (5, 20), (0, 15)]


def jump(q, n, T, a, b):
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; d = np.hypot(xy[:, None, 0] - q[None, :, 0], xy[:, None, 1] - q[None, :, 1]); j = d.argmin(1); r = d.min(1) * np.sign(((xy - q[j]) * n[j]).sum(1)); ok = (j > 1) & (j < len(q) - 2) & np.isfinite(T); o = []
    for x in np.arange(0, s[-1], WIN):
        z = ok & (s[j] >= x) & (s[j] < x + WIN); w, c = z & (r >= a) & (r <= b), z & (r <= -a) & (r >= -b)
        if w.any() and c.any(): o.append((T[w].mean() - T[c].mean(), r[w].mean() - r[c].mean()))
    return o


def job(e):
    o = []
    for t in pd.date_range(e[1], e[2], freq='h'):
        if t not in AT.index: continue
        T, V, U = (D.loc[t].values.astype(float) for D in (AT, AV, AU))
        for m in FL.lines(*(K.interp(xy, v, mask) for v in (T, V, U)), [13.0]):
            for sh in (0, 25):
                for i, (a, b) in enumerate(AB):
                    for h in (0, 1): o += [(e[0], t, sh, i, h, *z) for z in jump(m['xy'] - sh * m['wn'], m['wn'], T + h * alt * .006, a, b)]
    return o


if __name__ == '__main__':
    A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); N = [n for n in S if n in A]; xy = K.station_xy(S, N); mask = K.make_mask(xy); alt = np.array([S[n][2] for n in N]); E = pd.read_csv(sys.argv[3], parse_dates=['start', 'end']); E = E[(E.event <= 300) & E.excluded.isna()]
    g = lambda c: pd.DataFrame({n: A[n][~A[n].index.duplicated()][c]['2009-10-31':'2025-04-02'] for n in N}); AT, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); del A; AV, AU = ((-ws * f(wd)).mask(ws == 0, 0.0) for f in (np.cos, np.sin))
    d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1]); np.fill_diagonal(d, 999); print('一番近い地点までの距離 [km] 10,50,90%', np.percentile(d.min(1), [10, 50, 90]).round(1))
    for i, (a, b) in enumerate(AB):
        o = []
        for th in np.radians(np.arange(0, 180, 15)):
            n = np.array([np.cos(th), np.sin(th)])
            for c in np.arange(-60, 61, 6): l = np.arange(-90, 91, 2.5); q = c * n + l[:, None] * np.array([-n[1], n[0]]); o += [z[0] for z in jump(q, np.tile(n, (len(q), 1)), 5 * np.clip((xy @ n - c) / 10 + .5, 0, 1), a, b)]
        print(f'理想の前線(段差5℃) 線から{a}〜{b} km の地点: 中央値 {np.median(o):.1f}℃ 10〜90% {np.percentile(o, 10):.1f}〜{np.percentile(o, 90):.1f}')
    with Pool(3) as p: B = pd.DataFrame(sum(p.map(job, [(e.event, e.start, e.end) for e in E.itertuples()], chunksize=10), []), columns='event t shift band alt dT dist'.split())
    H = B.groupby(['shift', 'band', 'alt', 'event', 't']).agg(mean=('dT', 'mean'), mx=('dT', 'max'), dist=('dist', 'mean')).reset_index(); H.to_csv(sys.argv[4], index=False)
    for (sh, i, h), z in H.groupby(['shift', 'band', 'alt']): e = z.groupby('event')['mean'].median(); m = z.groupby('event').mx.max(); print(f'ずらし{sh} {AB[i]} 標高補正{h}: 時刻 {len(z)} 事例 {len(e)} 間の距離 {z.dist.median():.0f} km  事例の中央値 {e.median():.1f}℃ (25〜75% {e.quantile(.25):.1f}〜{e.quantile(.75):.1f})  事例の値が5以上 {(e >= 5).sum()}、4以上 {(e >= 4).sum()}、10以上 {(e >= 10).sum()}  どこかで5以上 {(m >= 5).sum()}  時刻のうち5以上 {(z["mean"] >= 5).mean() * 100:.0f}%')
