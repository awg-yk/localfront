"""説明用(2026-12-30、ユーザー「ドロネーの三角形で三辺の気温差の和の大きさで、地図上に三角形ごとに順位を付けたらどうなるか。図で見たい」)。
三辺の気温差の和は、いつも (一番高い気温 − 一番低い気温) × 2 になる。比べる用に、三辺の温度傾度(気温差 ÷ 距離)の和の順位も描く。三角形は、三辺とも 40 km 以内のもの。
黒 = 今の線、紫 = 「両端を延ばす」案の線(F > 0。viewer/ends.json)
使い方: python3 explain_triangle_rank.py <viewer> <出力.png> <No> <時刻の順番,…>"""
import sys, json
from multiprocessing import Pool
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from scipy.spatial import Delaunay
import kanto_grid as K
VW = sys.argv[1]; M = json.load(open(f'{VW}/events.json')); R = json.load(open(f'{VW}/ends.json')); XY = lambda p: (np.asarray(p, float) - [140, 36]) * [K.KX, K.KY]
xy = XY([[s['lon'], s['lat']] for s in M['st']]); N = [s['n'] for s in M['st']]; TR = Delaunay(xy); ED = ((0, 1), (1, 2), (0, 2)); D = np.stack([np.hypot(*(xy[TR.simplices[:, a]] - xy[TR.simplices[:, b]]).T) for a, b in ED], 1); OK = D.max(1) <= 40
SHOW = {'牛久', '千葉', '木更津', '土浦', '鉾田', '鹿嶋', '越谷', '横浜', '勝浦', '佐倉', '船橋'}
CLS = {'stationary', 'middle', 'moving', 'none'}


def rank(T, grad):
    """三角形ごとの値と順位(1 = 一番大きい)。使わない三角形は順位 0"""
    d = np.stack([abs(T[TR.simplices[:, a]] - T[TR.simplices[:, b]]) for a, b in ED], 1); s = (d / D * 10 if grad else d).sum(1); s[~OK | ~np.isfinite(s)] = -1; o = np.argsort(-s); r = np.zeros(len(s), int); r[o] = np.arange(1, len(s) + 1); r[s < 0] = 0; return s, r


def through(q, r):
    """線が通る三角形の順位(2.5 km ごと)"""
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; x = np.arange(0, d[-1], 2.5); k = TR.find_simplex(np.c_[np.interp(x, d, q[:, 0]), np.interp(x, d, q[:, 1])]); v = r[k[k >= 0]]; return v[v > 0]


def temp(f): return np.array([np.nan if v is None else v / 10 for v in f['T']])


def one(e):
    o = []
    for f, z in zip(json.load(open(f"{VW}/ev_{e['id']}.json"))['frames'], R[str(e['id'])]):
        if not f['in']: continue
        L = [m for m in f['lines'] if m['ok'] == 1]; T = temp(f)
        if not L or not z: continue
        w = []
        for g in (0, 1):
            s, r = rank(T, g); n = (r > 0).sum(); top = set(np.flatnonzero((r > 0) & (r <= 10))); a = set(); [a.add(k) for k in top if any(j in top for j in TR.neighbors[k])]; b, c = through(XY(L[0]['p']), r), through(XY(np.array(z[1]) / 1000), r); seen = set(); best = 0
            for k in top:
                if k in seen: continue
                st, grp = [k], set()
                while st:
                    x = st.pop()
                    if x in grp: continue
                    grp.add(x); st += [j for j in TR.neighbors[x] if j in top and j not in grp]
                seen |= grp; best = max(best, len(grp))
            w += [np.mean(b <= 10), np.mean(c <= 10), np.median(b) / n, np.median(c) / n, best, xy[TR.simplices[list(top)]].mean(1)[:, 1].__gt__(45).mean(), D[list(top)].max(1).mean(), np.bincount(TR.simplices[list(top)].ravel()).max()]
        o.append(w)
    return o


if __name__ == '__main__':
    with Pool(4) as p: W = np.array([w for o in p.imap(one, [e for e in M['events'] if e['cls'] in CLS], chunksize=8) for w in o])
    print('三角形', OK.sum(), '長い辺の平均', D[OK].max(1).mean().round(1), '時刻', len(W)); C = ['黒 上位10を通る割合', '紫 上位10', '黒 通る三角形の順位(中央/全体)', '紫 順位', '上位10のうち一番大きいかたまり', '上位10のうち北(北緯36.4度より北)', '上位10の長い辺', '上位10のうち同じ1地点を頂点にもつ数(最大)']
    for g, nm in enumerate(('気温差の和', '傾度の和')): print(nm, {c: round(float(np.nanmean(W[:, g * 8 + k])), 2) for k, c in enumerate(C)})
    plt.rcParams.update({'font.family': 'IPAPGothic', 'font.size': 13}); F = json.load(open(f'{VW}/ev_{sys.argv[3]}.json'))['frames']; J = [int(v) for v in sys.argv[4].split(',')]; fig, ax = plt.subplots(2, len(J), figsize=(9.6 * len(J), 20.5), constrained_layout=True)
    for c, j in enumerate(J):
        f = F[j]; T = temp(f)
        for g in (0, 1):
            a = ax[g, c]; s, r = rank(T, g); col = lambda k: '#c2410c' if k <= 5 else '#f59e42' if k <= 10 else '#fcd9a8' if k <= 20 else '#f4f4f2'; I = np.flatnonzero(r > 0); a.add_collection(PolyCollection([xy[TR.simplices[i]] for i in I], facecolors=[col(r[i]) for i in I], edgecolors='#8a8a8a', linewidths=.8)); L = [m for m in f['lines'] if m['ok'] == 1]; z = R[sys.argv[3]][j]
            for q, co in ([(XY(L[0]['p']), 'k')] if L else []) + ([(XY(np.array(z[1]) / 1000), '#7c1fe0')] if z else []): a.plot(*q.T, color='w', lw=8, zorder=4); a.plot(*q.T, color=co, lw=5, zorder=5)
            for i in I[r[I] <= 20]: a.text(*xy[TR.simplices[i]].mean(0), str(r[i]), ha='center', va='center', fontsize=19 if r[i] <= 10 else 14, color='#111', zorder=8, bbox=dict(boxstyle='circle,pad=.18', fc='w', ec='#111' if r[i] <= 10 else '#999', lw=1.2))
            for (x, y), v, n in zip(xy, T, N):
                if np.isfinite(v): a.text(x, y, f'{n}\n{v:.1f}' if n in SHOW else f'{v:.1f}', ha='center', va='center', fontsize=11.5, color='#143a6b', zorder=7, clip_on=True, bbox=dict(boxstyle='round,pad=.1', fc='w', ec='none', alpha=.85))
            a.set(xlim=(-92, 82), ylim=(-124, 98), aspect='equal', xticks=[], yticks=[]); [v.set_visible(False) for v in a.spines.values()]; a.set_title(f"{('三辺の気温差の和', '(比べる用)三辺の温度傾度の和')[g]}の順位  {int(f['t'][11:13])}時", fontsize=21)
    fig.suptitle(f"No.{sys.argv[3]}  丸の数字 = 順位(20位まで)。赤 1〜5位、橙 6〜10位、薄い橙 11〜20位。黒 = 今の線、紫 = 案の線", fontsize=20); fig.savefig(sys.argv[2], dpi=62, facecolor='white')
