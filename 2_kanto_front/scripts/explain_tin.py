"""説明用: TIN(ドロネー三角形分割 + 線形補間)と薄板スプラインで、前線形成関数と線がどう変わるか(2026-12-30、ユーザーの質問)。
線は、その時刻だけで、線に沿った前線形成関数の合計が一番大きい等温線(±10 km の寄せの前。どちらの補間も同じ選び方)。
使い方: python3 explain_tin.py <hourly.pkl> <地点.csv> <viewer> <出力.png> <時刻>"""
import sys; OUT, TM = sys.argv[4:6]
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from multiprocessing import Pool
from scipy.spatial import cKDTree, Delaunay
import kanto_interp_front_test as I, kanto_step_field_test as Q, kanto_grid as K, kanto_front_line as FL
KS = {'薄板スプライン(今)': '薄板スプライン(今)', 'TIN': '三角形の直線補間'}


def field(X, f):
    F = []
    for k in range(3): ok = np.isfinite(X[:, k]); z = np.full(K.GX.shape, np.nan); z[Q.mask] = f(Q.xy[ok], X[ok][:, [k]], np.c_[K.GX[Q.mask], K.GY[Q.mask]])[:, 0]; F.append(z)
    return F


def line(F, sig):
    s = FL.SIG; FL.SIG = sig
    try: p = FL.prepare(*F); C = FL.candidates(p); return p, (max(C, key=lambda m: m['ff'] * m['len'])['xy'] if C else None)
    finally: FL.SIG = s


def one(a): X = np.array(I.A.sel(a[1])).T; return a[1], [line(field(X, I.M[k]), FL.SIG)[1] for k in KS.values()]
def apart(a, b): return np.median(cKDTree(FL.resample(b)).query(a)[0])


if __name__ == '__main__':
    L = Q.lines_now(); I.A = Q.Data(pd.DatetimeIndex(sorted({t for _, t, _ in L}))); E = sorted({e for e, _, _ in L})[::3]; S = [x for x in L if x[0] in set(E)]
    with Pool(4) as p: R = dict(p.imap(one, S, chunksize=8))
    H = pd.Timedelta('1h'); D = [apart(a, b) for a, b in R.values() if a is not None and b is not None]; print('事例', len(E), '時刻', len(R), '2つの線の差 中央・90%', np.percentile(D, [50, 90]).round(1), '10 km以内', np.mean(np.array(D) <= 10).round(2)); both = [t for t, v in R.items() if all(x is not None for x in v)]
    for k, n in enumerate(KS):
        q = [R[t][k] for t in both]; c = np.array([np.hypot(*np.diff(x, axis=0).T).sum() / max(np.hypot(*(x[-1] - x[0])), 1) for x in q]); m = [apart(R[t][k], R[t + H][k]) for t in both if t + H in both]; print(n, '線あり', sum(v[k] is not None for v in R.values()), '曲がり 中央', np.median(c).round(2), '1.5倍以上', np.mean(c >= 1.5).round(3), '1時間の離れ 中央・90%', np.percentile(m, [50, 90]).round(1), '20 km超', np.mean(np.array(m) > 20).round(3))
    plt.rcParams.update({'font.family': 'IPAPGothic', 'font.size': 14}); t = pd.Timestamp(TM); X = np.array(I.A.sel(t)).T; f, ax = plt.subplots(1, 2, figsize=(15, 8.2), constrained_layout=True)
    for a, (n, k) in zip(ax, KS.items()):
        F = field(X, I.M[k]); p = FL.prepare(*F); q = line(F, FL.SIG)[1]; raw = FL.frontogenesis(*F); im = a.pcolormesh(K.GX, K.GY, np.where(raw > 0, raw, np.nan), cmap='Purples', vmin=0, vmax=25, shading='nearest'); a.contour(K.GX, K.GY, np.ma.masked_invalid(F[0]), np.arange(-20, 30, 1.), colors='#b4602a', linewidths=.9)
        if k == '三角形の直線補間': a.triplot(*Q.xy.T, Delaunay(Q.xy).simplices, color='#999', lw=.5)
        a.scatter(*Q.xy.T, s=16, color='#222', zorder=4); a.quiver(*Q.xy.T, X[:, 2], X[:, 1], color='#1F4E79', scale=115, width=.0035, zorder=5)
        if q is not None: a.plot(*q.T, color='w', lw=7, zorder=5); a.plot(*q.T, color='#191919', lw=4, zorder=6)
        a.set(xlim=(-88, 82), ylim=(-105, 75), xticks=[], yticks=[], aspect='equal'); [s.set_visible(False) for s in a.spines.values()]; a.set_title(n if k != '三角形の直線補間' else 'TIN(三角形の中を直線で補間)', loc='left', fontsize=18)
    f.colorbar(im, ax=ax, shrink=.6, label='前線形成関数(ならす前、℃/100 km/時)'); f.suptitle(f'{t:%Y-%m-%d %H時}: TINでは、前線形成関数が三角形ごとの値になる(黒 = 不連続線、茶 = 1 ℃ごとの等温線)', x=.01, ha='left', fontsize=18); f.savefig(OUT, dpi=110)
