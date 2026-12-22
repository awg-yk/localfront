"""前線の1時間の移動を、スタート地点の格子ごと・事例ごとに計算し、代表の矢印の図を描く(2026-12-22 にユーザーが決めた数え方)。

1. ある時刻の前線の線の各点(2 kmおき)から、1時間後の線の一番近い点(40 km以内)までの移動を測り、前線に直角な成分をとる(正 = 冷たい側へ、km/h)。
2. スタート地点の0.05°の格子でまとめる(中央値)。1つの格子に1つの事例が何時間もいたときは、時刻の中央値 v をその事例の速度とする。
   向き(ux, uy)は、速度が v に一番近い時刻の、冷たい側への単位ベクトル。
出力1: <data>/speed_cell_events.csv.gz(1行 = 格子 × 事例。分類は kanto_speed_cells.py)
出力2: 図 <figures>/3_speed/arrows_cells.png(暖気移流・寒気移流 = 10事例以上の格子(NMIN_CELL)の代表の矢印。長さは地図の縮尺どおりの速さの中央値、向きは平均。停滞 = 5事例以上の格子の事例数。海の上の格子は観測点がなく位置が不確かなので薄くする)
使い方: python3 kanto_speed_arrows.py <hourly.pkl> <stations.csv> <data> <figures> <viewer> <標高タイル>   (<hourly.pkl> を - にすると、計算を省いて図だけ描き直す)
"""
import sys
from multiprocessing import Pool
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_speed as KS, kanto_speed_map as M
from kanto_dem import load_dem
from kanto_speed_cells import cell_events
plt.rcParams['font.family'] = 'IPAGothic'; COL = dict(adv='#B8451A', stall='#6A51A3', ret='#2B5C8A'); NM = dict(adv='暖気移流(冷たい側へ)', stall='停滞(2 km/h 未満)', ret='寒気移流(暖かい側へ)'); INK = '#13213C'; NMIN_CELL, NMIN_STALL, FADE = 10, 5, .3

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
    q = g.groupby(['iy', 'ix', 'e']).v; g['m'] = q.transform('median'); g['n'] = q.transform('size'); g['d'] = (g.v - g.m).abs(); return g.sort_values(['d', 'i']).drop_duplicates(['iy', 'ix', 'e'])

if __name__ == '__main__':
    HP, SP, D, Fg, VW, DEM = sys.argv[1:7]; sp = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end'])
    if HP != '-':
        with Pool(None, initializer=M.init, initargs=(HP, SP, D)) as p: g = pd.concat([r for r in p.imap_unordered(one, [(int(r.event), r.start, r.end) for r in sp.itertuples()], chunksize=4) if r is not None])
        h = np.hypot(g.ux, g.uy); g['ux'] /= h; g['uy'] /= h; g['lat'] = (g.iy * .05).round(2); g['lon'] = (g.ix * .05).round(2)
        g.rename(columns=dict(e='event'))[['lat', 'lon', 'event', 'm', 'n', 'ux', 'uy']].rename(columns=dict(m='v')).sort_values(['lat', 'lon', 'event']).round(3).to_csv(f'{D}/speed_cell_events.csv.gz', index=False)
    g = cell_events(D); print(len(g), g.type.value_counts().to_dict())
    E, sea, px, py = load_dem(VW, DEM); bg = matplotlib.colors.ListedColormap(['#F6F4EE', '#D3E4F2']); fig, ax = plt.subplots(1, 3, figsize=(30, 11), gridspec_kw=dict(wspace=.03))
    for x, ty in zip(ax, COL):
        x.imshow(np.where(sea, 1., 0.), cmap=bg, extent=(0, E.shape[1], E.shape[0], 0)); x.contour(np.where(np.isnan(E), 0, E), levels=[200], colors='#A79A7C', linewidths=.8, origin='upper', extent=(0, E.shape[1], E.shape[0], 0))
        x.set_xlim(px(138.95), px(140.95)); x.set_ylim(py(34.98), py(36.76)); x.set_xticks([]); x.set_yticks([]); x.set_title(NM[ty], fontsize=38, color=INK, pad=12)
        q = g[g.type == ty].groupby(['lat', 'lon']).agg(n=('v', 'size'), v=('v', 'median'), ux=('ux', 'mean'), uy=('uy', 'mean')).reset_index(); q = q[q.n >= (NMIN_STALL if ty == 'stall' else NMIN_CELL)]; X, Y = px(q.lon.values), py(q.lat.values); al = np.where(sea[Y.astype(int), X.astype(int)], FADE, 1.)
        if ty == 'stall':
            x.scatter(X, Y, s=q.n * 6, color=COL[ty], alpha=.75 * al, lw=0)
            for k in (10, 30, 60): x.scatter([], [], s=k * 6, color=COL[ty], alpha=.75, label=f'{k}事例')
            x.legend(fontsize=29, loc='upper left', framealpha=.95, handletextpad=.3, borderpad=.3, labelspacing=.3)
        else:
            z = np.hypot(q.ux, q.uy) / q.v.values; x.quiver(X, Y, px(q.lon.values + (q.ux / z).values / K.KX) - X, py(q.lat.values + (q.uy / z).values / K.KY) - Y, angles='xy', scale_units='xy', scale=1, color=[matplotlib.colors.to_rgba(COL[ty], v) for v in al], width=.0036, headwidth=3.6, headlength=4, headaxislength=3.6)
            a, b = px(140.45), px(140.45 + 20 / K.KX); x.plot([a, b], [py(35.03)] * 2, color=INK, lw=6); x.text((a + b) / 2, py(35.05), '20 km', ha='center', va='bottom', fontsize=30, color=INK)
    fig.savefig(f'{Fg}/3_speed/arrows_cells.png', dpi=100, facecolor='white', bbox_inches='tight', pad_inches=.12)
