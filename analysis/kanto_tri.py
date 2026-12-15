"""三角形法による前線の検出(試行)。

考え方: 観測点を三角形で結び、3地点の気温に平面を当てはめて、三角形ごとの気温の傾きを出す(補間はしない)。
手順
 1. 59地点をドロネー三角形分割で結ぶ。辺が MAX_EDGE km を超える三角形と、最小の角が MIN_ANGLE 度未満の細長い三角形は使わない。
 2. 毎時、三角形ごとに 気温の傾き G [℃/100 km] を出す(3地点を通る平面の傾き)。
 3. 傾きの強い三角形 = G がしきい値以上。しきい値は冬の全時刻・全三角形の G の上位5%(16冬 2009/10〜2024/25)。
 4. 辺を共有する傾きの強い三角形のかたまりを作る。かたまりの長さ(頂点どうしの最大距離)が L_MIN km 以上で、
    かたまりの風の差 dv(各三角形の、一番暖かい頂点と一番冷たい頂点の南風成分の差)の平均が DV_MIN 以上なら、その時刻は「前線あり」。
    mode='tri' にすると、風の差を三角形ごとに判定してからかたまりを作る(最初の版。1地点の風向のぶれで帯が途切れやすい)。
 5. 前線ありが3時間以上続けば1事例(1時間の途切れは可)。
使い方: python3 kanto_tri.py <hourly.pkl> <stations.csv> <out/data> <out/figures>
"""
import sys, pickle, itertools
import numpy as np, pandas as pd
from scipy.spatial import Delaunay
import kanto_grid as K
from kanto_front_hourly import load_stations
from kanto_grid_cells import event_spans

MAX_EDGE = 40.0; MIN_ANGLE = 20.0; DV_MIN = 2.0; L_MIN = 50.0


def build(S, names):
    """三角形の網: 頂点の番号 tri (n,3)、傾きを出す行列 M (n,2,3)、隣の三角形 nb (n,3)。"""
    xy = K.station_xy(S, names); D = Delaunay(xy); keep = []
    for s in D.simplices:
        p = xy[s]; e = [np.hypot(*(p[i] - p[(i + 1) % 3])) for i in range(3)]
        ang = [np.degrees(np.arccos(np.clip((e[(i + 1) % 3] ** 2 + e[(i + 2) % 3] ** 2 - e[i] ** 2) / (2 * e[(i + 1) % 3] * e[(i + 2) % 3]), -1, 1))) for i in range(3)]
        keep.append(max(e) <= MAX_EDGE and min(ang) >= MIN_ANGLE)
    keep = np.array(keep); tri = D.simplices[keep]
    # 平面 T = a x + b y + c を3地点から解く: [a,b] = M @ T(3地点)
    M = np.array([np.linalg.inv(np.c_[xy[s], np.ones(3)])[:2] for s in tri])
    idx = -np.ones(len(D.simplices), int); idx[keep] = np.arange(keep.sum())
    nb = np.array([[idx[j] if j >= 0 else -1 for j in D.neighbors[k]] for k in np.where(keep)[0]])
    return xy, tri, M, nb


def grad(M, tri, T):
    """T: (時刻, 地点) → G (時刻, 三角形) [℃/100 km]、勾配ベクトル (時刻, 三角形, 2)。"""
    v = T[:, tri]                                   # (h, n, 3)
    g = np.einsum('nij,hnj->hni', M, v)             # ℃/km
    return np.hypot(g[..., 0], g[..., 1]) * 100, g


def front_flags(G, Vs, T, tri, nb, xy, thr, dv_min=DV_MIN, l_min=L_MIN, mode='band'):
    """毎時の「前線あり」と、前線の三角形(真偽の配列)を返す。"""
    v = T[:, tri]; w = Vs[:, tri]
    iw = np.nanargmax(np.where(np.isfinite(v), v, -np.inf), axis=2); ic = np.nanargmin(np.where(np.isfinite(v), v, np.inf), axis=2)
    dv = np.take_along_axis(w, iw[..., None], 2)[..., 0] - np.take_along_axis(w, ic[..., None], 2)[..., 0]
    on = (G >= thr) & (dv >= dv_min) if mode == 'tri' else (G >= thr)
    flag = np.zeros(len(G), bool); keep_on = np.zeros_like(on)
    for h in np.where(on.any(1))[0]:
        seen = set()
        for k in np.where(on[h])[0]:
            if k in seen: continue
            comp = [k]; st = [k]; seen.add(k)
            while st:
                a = st.pop()
                for b in nb[a]:
                    if b >= 0 and on[h, b] and b not in seen: seen.add(b); comp.append(b); st.append(b)
            pts = xy[np.unique(tri[comp])]
            L = max(np.hypot(*(p - q)) for p, q in itertools.combinations(pts, 2))
            if L >= l_min and (mode == 'tri' or np.nanmean(dv[h, comp]) >= dv_min): flag[h] = True; keep_on[h, comp] = True
    return flag, keep_on


def frames(A, names, lo, hi):
    T = pd.DataFrame({n: A[n].temp for n in names}).loc[lo:hi]
    ws = pd.DataFrame({n: A[n].ws for n in names}).loc[lo:hi]; wd = pd.DataFrame({n: A[n].wd for n in names}).loc[lo:hi]
    Vs = -ws * np.cos(np.radians(wd)); Vs[ws == 0] = 0.0
    m = T.index.month.isin([12, 1, 2])
    return T[m], Vs[m]


if __name__ == '__main__':
    A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); O, FIG = sys.argv[3], sys.argv[4]
    names = [n for n in S if n in A]; xy, tri, M, nb = build(S, names)
    print('三角形', len(tri))
    # 気候値(16冬)
    T, V = frames(A, names, '2009-12-01 01:00', '2025-03-01 00:00')
    Gall, _ = grad(M, tri, T.values); gv = Gall[np.isfinite(Gall)]
    q = {k: float(np.percentile(gv, 100 - k)) for k in (50, 10, 5, 3, 1)}
    print('三角形の冬の傾き(上位%: ℃/100 km)', {k: round(v, 1) for k, v in q.items()})
    # 2023/24冬
    T, V = frames(A, names, '2023-12-01 01:00', '2024-03-01 00:00'); G, _ = grad(M, tri, T.values)
    L = pd.read_csv(f'{O}/front_event_labels.csv'); lab = [(pd.Timestamp(str(d)[:10]).date(), l) for d, l in zip(L.date, L.label)]
    Eg = pd.read_csv(f'{O}/grid_front_events_2023-12_2024-02_G22.6_L50.csv', parse_dates=['start', 'end'])
    def days(sp): return {d.date() for s, e in sp for d in pd.date_range(s.normalize(), e.normalize())}
    def score(sp):
        ds = days(sp); c = lambda k: sum(1 for d, l in lab if l == k and d in ds)
        return c('front'), c('front_weak'), c('not_front')
    nfr = sum(1 for d, l in lab if l == 'front')
    rows = []; best = None
    for mode, pct, lmin, dvm in itertools.product(('tri', 'band'), (10, 5, 3), (30, 50, 80), (1.0, 2.0, 3.0)):
        f, on = front_flags(G, V.values, T.values, tri, nb, xy, q[pct], dvm, lmin, mode)
        sp = event_spans(pd.Series(f, index=T.index)); a, b, c = score(sp)
        rows.append(dict(mode=mode, top=pct, thr=round(q[pct], 1), L_min=lmin, dv_min=dvm, events=len(sp), front=f'{a}/{nfr}', weak=b, not_front=c,
                         starts=', '.join(s.strftime('%m/%d %H') for s, e in sp) if (mode, pct, lmin, dvm) == ('band', 5, 50, 2.0) else ''))
        if (mode, pct, lmin, dvm) == ('band', 5, 50, 2.0): best = (sp, on)
    R = pd.DataFrame(rows); pd.options.display.width = 250; pd.options.display.max_colwidth = 200
    print(R.drop(columns='starts').to_string(index=False))
    sp, on = best
    a, b, c = score([(r.start, r.end) for r in Eg.itertuples()])
    out = ['# 三角形法の試行(2023/24冬)', '', f'三角形 {len(tri)}個(辺 <= {MAX_EDGE:g} km、最小の角 >= {MIN_ANGLE:g}°)。冬の傾きの上位5% = {q[5]:.1f}、10% = {q[10]:.1f}、3% = {q[3]:.1f}、中央値 {q[50]:.1f} ℃/100 km。', '',
           '## 既定(かたまりで風の差を見る版、上位5%、50 km、2 m/s)の事例', '', ', '.join(f'{s:%m/%d %H}〜{e:%m/%d %H}' for s, e in sp), '',
           f'格子法(0.05°、既定): {len(Eg)}事例 ' + ', '.join(f'{r.start:%m/%d %H}〜{r.end:%m/%d %H}' for r in Eg.itertuples()) + f'  目視「前線」{a}/{nfr}、弱い{b}、前線でない{c}', '',
           '## 条件を変えた結果(mode: tri=三角形ごとに風の差を判定、band=かたまりの平均で判定)', '', R.drop(columns='starts').to_string(index=False)]
    open(f'{O}/tri_test_2023-24.md', 'w').write('\n'.join(out))
    np.savez(f'{O}/tri_test_2023-24.npz', tri=tri, xy=xy, on=on, t=T.index.values.astype('datetime64[h]').astype(str))
    print('\n'.join(out[:8]))
