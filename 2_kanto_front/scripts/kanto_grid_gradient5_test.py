"""試し(2026-12-30、ユーザー「ドロネー三角形を使わず、格子法で 5 ℃/10 km 以上の格子を探すことは可能か」)。採用していない。
1) 今の268事例の時刻で、格子の温度傾度がどこまで大きくなるか  2) 答えの分かっている前線(幅10 km で 5・10 ℃ 変わる)を同じ地点で測って格子にしたとき、どの大きさに見えるか
使い方: python3 kanto_grid_gradient5_test.py <hourly.pkl> <地点.csv> <data> <何時刻おき>"""
import sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.interpolate import LinearNDInterpolator
import kanto_grid as K, kanto_front_line as FL, kanto_gradient_line_test as GL
TIN = lambda xy, v, m: np.where(m, LinearNDInterpolator(xy[np.isfinite(v)], v[np.isfinite(v)])(K.GX, K.GY), np.nan)
DX, DY = K.GX[0, 1] - K.GX[0, 0], K.GY[1, 0] - K.GY[0, 0]


def grad(Z): gy, gx = np.gradient(Z, DY, DX); return np.hypot(gx, gy) * 10     # ℃/10 km


def fields(v):
    Z = K.interp(G['xy'], v, G['mask']); return dict(スプライン=grad(Z), ならし=grad(FL.smooth(Z, FL.SIG)), 三角形の直線補間=grad(TIN(G['xy'], v, G['mask'])))


def pair(v): d = abs(v[G['A']] - v[G['B']]) / np.minimum(G['DS'], 10) * 10; return np.nanmax(d)


def real(i):
    v = G['T'][:, i].astype(float) if G['T'].shape[0] == len(G['N']) else G['T'][i].astype(float); F = fields(v); return [pair(v)] + [x for k in F for x in (np.nanmax(F[k]), np.nansum(F[k] >= 5))]


def fake(s):
    r = np.random.default_rng(s); a = r.uniform(0, np.pi); n = np.array([np.cos(a), np.sin(a)]); c = r.uniform([-45, -70], [45, 45]); o = []
    for dT in (5, 10):
        v = dT * np.clip(((G['xy'] - c) @ n) / 10 + .5, 0, 1); v[~np.isfinite(G['T'][:, 0] if G['T'].shape[0] == len(G['N']) else G['T'][0])] = np.nan; F = fields(v); q = c + np.outer(np.arange(-40, 41, 5), [-n[1], n[0]]); o.append(pair(v))
        for k in F:
            i, j = np.round((q[:, 1] - K.GY[0, 0]) / DY).astype(int), np.round((q[:, 0] - K.GX[0, 0]) / DX).astype(int); w = (i >= 0) & (i < K.GX.shape[0]) & (j >= 0) & (j < K.GX.shape[1]); z = F[k][i[w], j[w]]; o += [np.nanmean(z), np.nanmax(z) if np.isfinite(z).any() else np.nan]
    return o


if __name__ == '__main__':
    HP, SPT, D, ST = sys.argv[1:5]; X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); X = X[X.excluded.isna()]; H = pd.DatetimeIndex([t for a, b in zip(X.start, X.end) for t in pd.date_range(a, b, freq='h')])[::int(ST)]; G = GL.setup(HP, SPT, H); pd.set_option('display.width', 200)
    with Pool(4) as p: R = pd.DataFrame(p.map(real, range(len(H)), chunksize=20), columns=['組の最大', 'スプライン 最大', 'スプライン 5以上の格子', 'ならし 最大', 'ならし 5以上の格子', '三角形 最大', '三角形 5以上の格子']); Q = np.array(p.map(fake, range(300), chunksize=10))
    print('時刻', len(R), '格子', int(G['mask'].sum()), '組が5以上', (R['組の最大'] >= 5).mean().round(3))
    for k in ('スプライン', 'ならし', '三角形'):
        m = R[f'{k} 最大']; a = np.arange(.5, 6, .1); y = R['組の最大'] >= 5; h = np.array([((m >= t) == y).mean() for t in a]); print(k, '最大の 中央・90%・最大', m.quantile([.5, .9, 1]).round(2).tolist(), ' 5以上の格子がある時刻', (m >= 5).mean().round(3), 'その格子の数', R.loc[m >= 5, f'{k} 5以上の格子'].median(), ' 組5℃の時刻の下から5%', m[y].quantile(.05).round(2))
    for d, dT in enumerate((5, 10)):
        q = Q[:, d * 7:(d + 1) * 7]; print(f'人工の前線 {dT} ℃/10 km: 組で5以上', (q[:, 0] >= 5 - 1e-6).mean().round(2), *[f'{k} 線の上の平均 {np.nanmedian(q[:, 1 + 2 * j]):.2f}・最大の所 {np.nanmedian(q[:, 2 + 2 * j]):.2f}・5以上がある {np.nanmean(q[:, 2 + 2 * j] >= 5):.2f}' for j, k in enumerate(('スプライン', 'ならし', '三角形'))], sep='\n   ')
