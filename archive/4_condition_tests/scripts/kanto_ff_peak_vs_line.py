"""説明用(2026-12-25、ユーザーの質問「F の値が大きいところを前線ラインにしないのはどうしてか」): 今の前線ライン(前線形成関数 F の帯の真ん中の気温 T* の等温線)と、F の峰(暖気側の向きに見て F が最大の点)を結んだ線を比べる。
峰の線にも同じ条件(F ≥ 1、温度傾度 上位20%、50 km 以上、途切れ20 km まで)をかける。300事例の線のある時刻から間引いて測る。
使い方(2_kanto_front/scripts で): PYTHONPATH=. python3 <このファイル> <hourly.pkl> <stations.csv> <data> <間引き> <図.png>"""
import sys, os, pickle
sys.path.insert(0, os.getcwd())
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_front_line as FL, kanto_profile_runs as PR
from kanto_common import load_stations
fi = lambda Z: FL.RI(FL.AX, Z, bounds_error=False); gr = lambda Z: np.gradient(Z, K.DY, K.DX)
A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); D = sys.argv[3]; N = [n for n in S if n in A]; xy = K.station_xy(S, N); mask = K.make_mask(xy); A = {n: A[n][~A[n].index.duplicated()][['temp', 'ws', 'wd']] for n in N}; THR = PR.threshold(D)


def field(t):
    q = np.array([A[n].loc[t].values if t in A[n].index else [np.nan] * 3 for n in N], float); w = np.radians(q[:, 2]); u, v = (np.where(q[:, 1] == 0, 0, -q[:, 1] * c(w)) for c in (np.sin, np.cos)); return [K.interp(xy, z, mask) for z in (q[:, 0], v, u)], u, v


def ridge(F, V, U):
    T, Vs, Us = (FL.smooth(Z, FL.SIG) for Z in (F, V, U)); f = FL.Field(F, F); H = FL.frontogenesis(T, Vs, Us); Ty, Tx = gr(T); g = np.hypot(Tx, Ty); nx, ny = Tx / g, Ty / g; d1 = lambda Z: (lambda q: q[1] * nx + q[0] * ny)(gr(Z)); Z = d1(H); R2, h = fi(d1(Z)), fi(H); C = []
    for q in FL.contour(Z, 0.0, FL.L_MIN, f):
        r = q[:, ::-1]; o = FL.bridge(q, (np.nan_to_num(h(r), nan=-9) >= FL.FMIN) & (np.nan_to_num(f.G(r)) >= THR) & (np.nan_to_num(R2(r), nan=9) < 0)); C += [q[i:j] for i, j in FL.spans(o) if FL.length(q[i:j]) >= FL.L_MIN]
    C.sort(key=lambda q: -FL.length(q)); seen = []; return [q[i:j] for q in C for i, j in FL.apart(q, seen, FL.L_MIN)], H, (fi(nx), fi(ny))


def bend(q): p = FL.resample(q, 10); a = np.unwrap(np.arctan2(*np.diff(p, axis=0).T[::-1])); return np.degrees(abs(np.diff(a)).sum()) / FL.length(q) * 100
def angle(q, n): d = np.gradient(q, axis=0); d /= np.hypot(*d.T)[:, None]; r = q[:, ::-1]; return np.nanmean(np.degrees(np.arcsin(np.clip(abs(d[:, 0] * n[0](r) + d[:, 1] * n[1](r)), 0, 1))))


def one(t):
    (F, V, U), _, _ = field(t); L = [m['xy'] for m in FL.lines(F, V, U, THR)]
    if not L: return None
    R, H, n = ridge(F, V, U); h = fi(H); o = dict(t=t, 峰あり=len(R) > 0, 曲がり_今=np.mean([bend(q) for q in L]), 角度_今=np.mean([angle(q, n) for q in L]), F_今=np.nanmean(h(np.concatenate(L)[:, ::-1])))
    if R: o.update(曲がり_峰=np.mean([bend(q) for q in R]), 角度_峰=np.mean([angle(q, n) for q in R]), F_峰=np.nanmean(h(np.concatenate(R)[:, ::-1])), 差km=np.median(cKDTree(np.concatenate(R)).query(np.concatenate(L))[0]))
    return o


if __name__ == '__main__':
    X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); X = X[X.excluded.isna()]; H = [t for e in X.itertuples() for t in pd.date_range(e.start, e.end, freq='h')][::int(sys.argv[4])]
    with Pool(4) as p: R = pd.DataFrame([r for r in p.imap_unordered(one, H, chunksize=4) if r])
    print('線のある時刻', len(R), ' 峰の線も引ける', f'{R.峰あり.mean():.0%}'); print(R.drop(columns=['t', '峰あり']).median().round(1).to_dict())
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams['font.family'] = 'IPAGothic'
    C = [('2009-12-30 20', 6), ('2013-03-10 09', 77), ('2024-03-20 04', 256)]; g = lambda p: (p[:, 0] / K.KX + 140, p[:, 1] / K.KY + 36); fig, ax = plt.subplots(1, 3, figsize=(18, 8.2)); x, y = g(xy)
    for a, (t, no) in zip(ax, C):
        (F, V, U), u, v = field(pd.Timestamp(t + ':00')); L = [m['xy'] for m in FL.lines(F, V, U, THR)]; Q, Hf, _ = ridge(F, V, U); im = a.pcolormesh(K.LON, K.LAT, np.where(Hf >= 1, Hf, np.nan), cmap='Purples', vmin=-1, vmax=15, alpha=.8, shading='nearest'); c = a.contour(K.LON, K.LAT, np.ma.masked_invalid(F), levels=np.arange(-10, 30, 2), colors='#a34700', linewidths=.8); a.clabel(c, fmt='%d℃', fontsize=10); a.quiver(x, y, u, v, scale=110, width=.004, color='#444')
        for i, q in enumerate(Q): a.plot(*g(q), color='#111', lw=2.6, ls='--', label='Fの一番大きい所を結んだ線' if i == 0 else None)
        for i, q in enumerate(L): a.plot(*g(q), color='#e0301e', lw=4, label='今の前線ライン' if i == 0 else None)
        a.set_aspect(1 / np.cos(np.radians(36))); a.set_xlim(139.1, 140.95); a.set_ylim(35.0, 36.6); a.axis('off'); a.set_title(f'No.{no}  {t}時', fontsize=16)
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h[::-1], l[::-1], loc='upper left', bbox_to_anchor=(.01, .93), ncol=2, frameon=False, fontsize=17); fig.suptitle('今の前線ラインは、F(前線形成関数)の大きい帯の真ん中を通っている', x=.02, ha='left', y=.985, fontsize=22); fig.tight_layout(rect=(0, .02, 1, .9)); fig.text(.02, .015, '紫 = F が 1 ℃/100 km/時以上(濃いほど大きい) / 茶 = 等温線(2 ℃ごと) / 矢印 = 地上の風', fontsize=15, color='#52514e'); fig.savefig(sys.argv[5], dpi=90, facecolor='white')
