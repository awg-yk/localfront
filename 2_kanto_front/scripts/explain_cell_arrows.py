"""1つの格子を通った全事例の、1時間の移動を矢印で重ねた図(スタート地点の格子で数える方法)。1事例 = 1本。
矢印 = 前線に直角な向きの1時間の移動(速度の計算に使う量)。1事例で何時間分もあるときは、速度が真ん中の値(中央値)に一番近い時刻の矢印の向きを使い、長さは真ん中の値にする。
どの事例も格子の中心から描く。円 = 2 km(内側が停滞)。
使い方: python3 explain_cell_arrows.py <hourly.pkl> <stations.csv> <data> <viewer> <標高タイル> <出力.png> <緯度,経度,名前> [...]
"""
import sys
from multiprocessing import Pool
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_speed as KS, kanto_speed_map as M
from kanto_dem import load_dem
plt.rcParams['font.family'] = 'IPAGothic'; COL = dict(adv='#B8451A', stall='#6A51A3', ret='#2B5C8A'); NM = dict(adv='暖気移流', stall='停滞', ret='寒気移流'); INK = '#13213C'
CELLS = [(float(a), float(b), c) for a, b, c in (s.split(',') for s in sys.argv[7:])]

def one(arg):
    e, s, f = arg; H = pd.date_range(s, f, freq='h'); st = [KS.hour_state(t) for t in H]; out = []
    for A, B, t in zip(st[:-1], st[1:], H):
        if not (A and B): continue
        ok = np.isfinite(A['n']).all(1)
        if ok.sum() < KS.NMIN: continue
        d, j = cKDTree(B['P']).query(A['P'][ok], distance_upper_bound=40.); m = np.isfinite(d)
        if m.sum() < KS.NMIN: continue
        pa, n = A['P'][ok][m], A['n'][ok][m]; v = -((B['P'][j[m]] - pa) * n).sum(1); la, lo = np.round((pa[:, 1] / K.KY + 36) / .05), np.round((pa[:, 0] / K.KX + 140) / .05)
        for c, (a, b, _) in enumerate(CELLS):
            q = (la == round(a / .05)) & (lo == round(b / .05))
            if q.any(): u = -n[q].mean(0); u /= np.hypot(*u); out.append((c, e, t, np.median(v[q]), *u))
    return out

if __name__ == '__main__':
    HP, SP, D, VW, DEM, OUT = sys.argv[1:7]; sp = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end'])
    with Pool(None, initializer=M.init, initargs=(HP, SP, D)) as p: R = pd.DataFrame([r for x in p.imap_unordered(one, [(int(r.event), r.start, r.end) for r in sp.itertuples()], chunksize=4) for r in x], columns=['c', 'e', 't', 'v', 'ux', 'uy'])
    E, sea, px, py = load_dem(VW, DEM); n = len(CELLS); fig, axs = plt.subplots(1, n, figsize=(10 * n, 10), squeeze=False, gridspec_kw=dict(wspace=.05)); W = 14 if n == 1 else 18
    for c, (la, lo, nm) in enumerate(CELLS):
        g = R[R.c == c]; md = g.groupby('e').v.median(); g = g.assign(m=g.e.map(md)); g = g.assign(d=(g.v - g.m).abs()).sort_values(['d', 't']).drop_duplicates('e'); g['type'] = np.where(g.m >= 2, 'adv', np.where(g.m <= -2, 'ret', 'stall'))
        x = axs[0, c]; kx = lambda k: px(lo + k / K.KX); ky = lambda k: py(la + k / K.KY)
        x.imshow(np.where(sea, 1., 0.), cmap=matplotlib.colors.ListedColormap(['#F6F4EE', '#D3E4F2']), extent=(0, E.shape[1], E.shape[0], 0))
        for i in range(-8, 9): x.axvline(px(lo + .05 * i + .025), color='#CFCABB', lw=1, zorder=1); x.axhline(py(la + .05 * i + .025), color='#CFCABB', lw=1, zorder=1)
        x.add_patch(plt.Rectangle((px(lo - .025), py(la + .025)), px(lo + .025) - px(lo - .025), py(la - .025) - py(la + .025), fc='#FFE08A', ec=INK, lw=2.5, zorder=2))
        th = np.linspace(0, 2 * np.pi, 100); out = 0
        for r in g.reindex(g.m.abs().sort_values(ascending=False).index).itertuples():
            L = abs(r.m); s = np.sign(r.m); k = min(1, (W - .4) / max(abs(r.m * r.ux), abs(r.m * r.uy), 1e-6)); out += k < 1
            x.annotate('', (kx(r.m * r.ux * k), ky(r.m * r.uy * k)), (kx(0), ky(0)), arrowprops=dict(arrowstyle='-|>', color=COL[r.type], lw=2.2, mutation_scale=17, shrinkA=0, shrinkB=0, alpha=.8), zorder=4 if r.type != 'stall' else 5)
        x.plot(kx(2 * np.cos(th)), ky(2 * np.sin(th)), color=INK, lw=2, ls='--', zorder=6)
        x.plot([kx(W - 6.2), kx(W - 1.2)], [ky(-W + 1.1)] * 2, color=INK, lw=4); x.text(kx(W - 3.7), ky(-W + 1.6), '5 km', ha='center', va='bottom', fontsize=19, color=INK)
        x.set_xlim(kx(-W), kx(W)); x.set_ylim(ky(-W), ky(W)); x.set_xticks([]); x.set_yticks([]); ct = g.type.value_counts()
        x.set_title(f'{nm}の格子を通った{len(g)}事例', fontsize=26, color=INK, pad=12)
        x.legend([Line2D([], [], color=COL[t], lw=5) for t in COL] + [Line2D([], [], color=INK, lw=2, ls='--')], [f'{NM[t]} {ct.get(t, 0)}事例' + (f'(真ん中の値 {g[g.type == t].m.abs().median():.1f} km)' if t != 'stall' else '(2 km未満)') for t in COL] + ['2 kmの円'], fontsize=19, loc='upper center', bbox_to_anchor=(.5, -.05 if out else -.01), frameon=False, handlelength=1.4)
        if out: x.set_xlabel(f'枠より長い{out}本は、枠のところで切ってある', fontsize=17, color=INK, labelpad=8)
        a = np.degrees(np.arctan2(g.ux * np.sign(g.m), g.uy * np.sign(g.m))) % 360; print(nm, ct.to_dict(), '枠の外', out, '最大', g.m.abs().max().round(1), {t: np.histogram((a[g.type == t] + 22.5) % 360, np.arange(0, 361, 45))[0].tolist() for t in ('adv', 'ret')}, '時刻数', R[R.c == c].groupby('e').size().median())
    fig.savefig(OUT, dpi=150, facecolor='white', bbox_inches='tight', pad_inches=.2)
