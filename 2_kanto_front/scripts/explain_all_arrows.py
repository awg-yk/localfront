"""全格子の1時間の移動の矢印(スタート地点の格子で数える方法、1格子で1事例 = 1本、長さは地図の縮尺どおり)。
出力1: 全部の矢印を重ねた図 / 出力2: 格子ごとの代表の矢印(暖気移流・寒気移流、5事例以上。長さ = 速さの中央値、向き = 平均の向き)と停滞の事例数
使い方: python3 explain_all_arrows.py <hourly.pkl> <stations.csv> <data> <viewer> <標高タイル> <出力1.png> <出力2.png>
"""
import sys
from multiprocessing import Pool
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_speed as KS, kanto_speed_map as M
from kanto_dem import load_dem
plt.rcParams['font.family'] = 'IPAGothic'; COL = dict(adv='#B8451A', stall='#6A51A3', ret='#2B5C8A'); NM = dict(adv='暖気移流(冷たい側へ)', stall='停滞(2 km/h 未満)', ret='寒気移流(暖かい側へ)'); INK = '#13213C'

def one(arg):
    e, s, f = arg; H = pd.date_range(s, f, freq='h'); st = [KS.hour_state(t) for t in H]; out = []
    for i, (A, B) in enumerate(zip(st[:-1], st[1:])):
        if not (A and B): continue
        ok = np.isfinite(A['n']).all(1)
        if ok.sum() < KS.NMIN: continue
        d, j = cKDTree(B['P']).query(A['P'][ok], distance_upper_bound=40.); m = np.isfinite(d)
        if m.sum() < KS.NMIN: continue
        pa, n = A['P'][ok][m], A['n'][ok][m]
        out.append(pd.DataFrame(dict(e=e, i=i, iy=np.round((pa[:, 1] / K.KY + 36) / .05).astype(int), ix=np.round((pa[:, 0] / K.KX + 140) / .05).astype(int), v=-((B['P'][j[m]] - pa) * n).sum(1), ux=-n[:, 0], uy=-n[:, 1])))
    if not out: return None
    g = pd.concat(out).groupby(['iy', 'ix', 'e', 'i']).agg(v=('v', 'median'), ux=('ux', 'mean'), uy=('uy', 'mean')).reset_index()
    g['m'] = g.groupby(['iy', 'ix', 'e']).v.transform('median'); g['d'] = (g.v - g.m).abs(); return g.sort_values(['d', 'i']).drop_duplicates(['iy', 'ix', 'e'])

if __name__ == '__main__':
    HP, SP, D, VW, DEM, O1, O2 = sys.argv[1:8]; sp = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end'])
    with Pool(None, initializer=M.init, initargs=(HP, SP, D)) as p: g = pd.concat([r for r in p.imap_unordered(one, [(int(r.event), r.start, r.end) for r in sp.itertuples()], chunksize=4) if r is not None])
    h = np.hypot(g.ux, g.uy); g['ux'] /= h; g['uy'] /= h; g['type'] = np.where(g.m >= 2, 'adv', np.where(g.m <= -2, 'ret', 'stall')); g['lat'] = g.iy * .05; g['lon'] = g.ix * .05; print(len(g), g.type.value_counts().to_dict())
    E, sea, px, py = load_dem(VW, DEM); bg = matplotlib.colors.ListedColormap(['#F6F4EE', '#D3E4F2'])
    def base(x, t):
        x.imshow(np.where(sea, 1., 0.), cmap=bg, extent=(0, E.shape[1], E.shape[0], 0)); x.contour(np.where(np.isnan(E), 0, E), levels=[200], colors='#A79A7C', linewidths=.6, origin='upper', extent=(0, E.shape[1], E.shape[0], 0))
        x.set_xlim(px(138.95), px(140.95)); x.set_ylim(py(34.95), py(36.8)); x.set_xticks([]); x.set_yticks([]); x.set_title(t, fontsize=25, color=INK, pad=10)
    def arrows(x, q, r, ty, **k):
        X, Y = px(q.lon.values), py(q.lat.values); dx, dy = r * q.ux.values, r * q.uy.values
        x.quiver(X, Y, px(q.lon.values + dx / K.KX) - X, py(q.lat.values + dy / K.KY) - Y, angles='xy', scale_units='xy', scale=1, color=COL[ty], **k)
    fig, x = plt.subplots(figsize=(12, 13)); base(x, f'全部の矢印({len(g):,}本)'); s = g.sample(frac=1, random_state=0)
    for ty in ('adv', 'ret', 'stall'): q = s[s.type == ty]; arrows(x, q, q.m.values, ty, width=.0009, headwidth=5, headlength=6, alpha=.35)
    x.legend([plt.Line2D([], [], color=COL[t], lw=5) for t in COL], [NM[t] for t in COL], fontsize=19, loc='lower right', framealpha=.95); fig.savefig(O1, dpi=130, facecolor='white', bbox_inches='tight', pad_inches=.15); plt.close(fig)
    fig, ax = plt.subplots(1, 3, figsize=(30, 11), gridspec_kw=dict(wspace=.03))
    for x, ty in zip(ax, COL):
        q = g[g.type == ty].groupby(['lat', 'lon']).agg(n=('m', 'size'), m=('m', 'median'), ux=('ux', 'mean'), uy=('uy', 'mean')).reset_index(); q = q[q.n >= 5]; base(x, NM[ty])
        if ty == 'stall': x.scatter(px(q.lon.values), py(q.lat.values), s=q.n * 5, color=COL[ty], alpha=.75, lw=0); [x.scatter([], [], s=k * 5, color=COL[ty], alpha=.75, label=f'{k}事例') for k in (10, 30, 60)]; x.legend(fontsize=20, loc='lower right', framealpha=.95)
        else:
            z = np.hypot(q.ux, q.uy); q = q.assign(ux=q.ux / z, uy=q.uy / z); arrows(x, q, q.m.values, ty, width=.0026, headwidth=4, headlength=4.5, headaxislength=4)
            a, b = px(140.62), px(140.62 + 10 / K.KX); x.plot([a, b], [py(35.02)] * 2, color=INK, lw=4); x.text((a + b) / 2, py(35.035), '10 km', ha='center', va='bottom', fontsize=20, color=INK)
    fig.savefig(O2, dpi=100, facecolor='white', bbox_inches='tight', pad_inches=.15)
