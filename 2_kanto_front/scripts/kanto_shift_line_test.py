"""選んだ等温線を、線を横切る断面ごとに、±R km の中の F値(前線形成関数、正の所)の重み付き平均の位置(重心)へ寄せる線(2026-12-28 に ±10 km を採用 = kanto_front_line.adjust。採用前の比べ。「±1 ℃ の代わりに ±20 km まで許容するのはどうか」というユーザーの案から)。R = 20 はアメダスの間隔、10 はその半分(2地点のあいだのどこかにある線を真ん中に引いたときの、位置の誤差の最大)。最後に、線に沿って 10 km(気温・風をならす幅と同じ)でならす。
等温線で事例を選んだあとに線を動かすだけなので、事例の選び方は変わらない。出力: 自分と交わる線の数、5 ℃以上の組と交わらなくなる時刻、続く時刻の離れ、比べの図。使い方: python3 kanto_shift_line_test.py <hourly.pkl> <地点.csv> <data> <図.png>"""
import sys
import numpy as np, pandas as pd
from multiprocessing import Pool
import kanto_grid as K, kanto_front_line as FL, kanto_strong_lines as SL, kanto_line_method_compare as MC


def crossed(p):
    """折れ線が自分と交わるか"""
    a, b = p[:-1], p[1:]; d = b - a; c = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]; r = a[None] - a[:, None]; D = c(d[:, None], d[None]); D = np.where(abs(D) < 1e-12, np.nan, D); t, u = c(r, d[None]) / D, c(r, d[:, None]) / D; k = np.triu(np.ones_like(D, bool), 2); return bool(((t > 0) & (t < 1) & (u > 0) & (u < 1) & k).any())


def one(i):
    if H[i] not in PK: return None
    F, V, U = (K.interp(xy, C[k][i], C['mask']) for k in 'TVU'); L = FL.lines(F, V, U, 0, pick=PK[H[i]], move=False)
    if not L: return None
    m = L[0]; p = FL.prepare(F, V, U); o = {}
    for R in (0, 10, 20):
        q = FL.shift(m['xy'], m['wn'], p['H'], R) if R else m['xy']; s = SL.sides(xy, A, B, dict(m, xy=q, wn=FL.normal(q, m['xy'], m['wn']))); d = (C['T'][i][A] - C['T'][i][B]) * s / np.minimum(DS, 10) * 10; k = (s != 0) & np.isfinite(d); o[R] = (q, crossed(q), bool(k.any() and d[k].max() >= SL.T_MIN), FL.length(q))
    return H[i], o


if __name__ == '__main__':
    HP, SPT, D, O = sys.argv[1:5]; C = MC.load(HP, SPT, D); H, xy = C['H'], C['xy']; PK = FL.picks(D); A, B = np.triu_indices(len(xy), 1); k = SL.neighbours(xy); A, B = A[k], B[k]; DS = np.hypot(*(xy[A] - xy[B]).T)
    with Pool(4) as p: X = dict(r for r in p.imap(one, range(len(H)), chunksize=20) if r)
    h = pd.Timedelta('1h')
    for R in (0, 10, 20): a = np.array([FL.away(X[t - h][R][0], X[t][R][0]) for t in X if t - h in X]); z = [x[R] for x in X.values()]; print(f'±{R} km: 自分と交わる {sum(q[1] for q in z)}/{len(z)}  5 ℃以上の組と交わらない {100 * np.mean([not q[2] for q in z]):.1f}%  50 km未満 {100 * np.mean([q[3] < 50 for q in z]):.1f}%  1時間の離れ 中央 {np.median(a):.2f} km、20 km超 {(a > 20).sum()}  今の線との離れ {np.median([FL.away(x[0][0], x[R][0]) for x in X.values()]):.1f} km')
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.family': 'IPAGothic', 'font.size': 14}); E = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end']); fig, ax = plt.subplots(3, 4, figsize=(21, 19.6), dpi=95)
    for a, n in zip(ax.ravel(), np.linspace(1, len(E), 12).round().astype(int)):
        e = E[E.event == n].iloc[0]; hs = pd.date_range(e.start, e.end, freq='h'); t = pd.Timestamp('2009-11-04 23:00') if n == 1 else min((x for x in hs if x in X), key=lambda x: abs(x - hs[len(hs) // 2])); i = H.get_loc(t); p = FL.prepare(*(K.interp(xy, C[q][i], C['mask']) for q in 'TVU')); a.pcolormesh(K.GX, K.GY, np.where(p['H'] > 0, p['H'], np.nan), cmap='Purples', vmin=0, vmax=5 if n == 1 else 10); c = a.contour(K.GX, K.GY, p['T'], np.arange(-20, 35), colors='#a34700', linewidths=.9); a.clabel(c, fmt='%d', fontsize=11); a.barbs(*xy.T, C['U'][i] * 2, C['V'][i] * 2, length=6.3, linewidth=1.1, color='#222', zorder=5)
        for R, co, lw, ls in ((20, '#1f6fd0', 2.6, '-'), (10, '#d0021b', 5, '-'), (0, '#111', 2.4, ':')): q = X[t][R][0]; a.plot(*q.T, color='white', lw=lw + 2 if R else 0, zorder=6); a.plot(*q.T, color=co, lw=lw, ls=ls, zorder=7)
        a.set_title(f'No.{n} {t:%Y-%m-%d %-H時}', fontsize=16); a.set_aspect('equal'); a.set_xlim(-95, 95); a.set_ylim(-125, 95); a.set_xticks([]); a.set_yticks([])
    fig.suptitle('赤 = 等温線から±10 kmの中でF値の重心へ寄せた線、青 = ±20 kmの中で寄せた線、黒の点線 = 今の線(等温線)。紫 = F値が大きい所', fontsize=19); fig.tight_layout(rect=(0, 0, 1, .98)); fig.savefig(O, facecolor='white')
