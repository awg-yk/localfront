"""藤部 (1992) の方法 + α: 急な変化(通過)の代わりに、地点の「状態」(暖かい空気の中か、冷たい空気の中か)の境目で前線を検出する。
補間は使わない。停滞する前線も拾えるようにするための試作。

【藤部 (1992) からそのまま使うもの】
  - 地点: 標高150 m未満(56地点)。気温は「全地点の平均からの差」(偏差)を使う(日変化を除くため)。
  - 流れ込みの条件 (a)〜(d): 銚子・館山・前橋・水戸のどれかで、決まった向き・強さの風が吹いている時刻だけを見る。
  - 風向の一致 (g): 流れ込んでいる縁の地点の風向と45°以内の風。
  - 8地点以上: 前線の事例には8地点以上が関わること。
【+α(変えたところ)】
  (1) 状態: 毎時、各地点を次のどちらかにする(どちらでもない地点もある)。
      暖かい地点 = 静穏でなく、風向が (g) を満たす(流れ込んでいる風が届いている)。
      冷たい地点 = 暖かい地点ではなく、静穏か、北寄りの風(南北の風の成分が0以下)。
  (2) 境目: となり合う2地点(ドロネー三角形の辺、40 km以下)の片方が暖かい地点、もう片方が冷たい地点で、
      気温の偏差の差(暖 − 冷)が DT_PAIR(3 ℃)以上。
  (3) 開いた線: 暖かい地点は、暖かい地点だけをたどって南の海岸(北緯35.45°以南の地点)とつながる。
      冷たい地点は、冷たい地点だけをたどって内陸北部(北緯36.0°以北の地点)とつながる。
      → 房総の丘陵の冷気だまりのような「閉じた」冷たい場所は除かれる。
  (4) 前線の時刻: 境目に関わる地点が8地点以上。前線の時刻が3時間以上続けば1事例(1時間の途切れは可)。
  動きは、事例の中の藤部の「通過」(kanto_fujibe.py の結果)の数と、境目の平均緯度の変化で見る。
出力: <data>/fujibe_plus_hours.csv、fujibe_plus_events.csv、fujibe_plus_summary.md
使い方: python3 kanto_fujibe_plus.py <hourly.pkl> <stations.csv> <data>
"""
import sys, pickle, math
import numpy as np, pandas as pd
from scipy.spatial import Delaunay
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from kanto_fujibe import INFLOW, in_range, angdiff

DT_PAIR, EDGE_KM, NMIN, DUR = 3.0, 40.0, 8, 3
LAT_WARM, LAT_COLD = 35.45, 36.0
KX = 111.2 * math.cos(math.radians(36)); KY = 111.2


def components(n, edges, keep):
    """keep の地点だけで、両端とも keep の辺でつないだ連結成分の番号。"""
    e = edges[keep[edges[:, 0]] & keep[edges[:, 1]]]
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    return connected_components(g, directed=False)[1]


def detect(A, st, dt_pair=DT_PAIR, nmin=NMIN, dur=DUR, months=(11, 12, 1, 2, 3)):
    names = [n for n in st['地点名'] if n in A]; s = st.set_index('地点名').loc[names]
    lat = s['緯度'].values; xy = np.c_[(s['経度'].values - 140) * KX, (lat - 36) * KY]
    tri = Delaunay(xy); E = set()
    for a, b, c in tri.simplices:
        for i, j in ((a, b), (b, c), (a, c)):
            E.add((min(i, j), max(i, j)))
    E = np.array(sorted(E)); E = E[np.hypot(*(xy[E[:, 0]] - xy[E[:, 1]]).T) <= EDGE_KM]
    IDX = pd.date_range('2009-11-01 00:00', '2025-03-31 23:00', freq='h'); IDX = IDX[IDX.month.isin(months)]
    T = pd.DataFrame({n: A[n].temp for n in names}).reindex(IDX)
    WS = pd.DataFrame({n: A[n].ws for n in names}).reindex(IDX).values
    WD = pd.DataFrame({n: A[n].wd for n in names}).reindex(IDX).values
    dep = T.sub(T.mean(1), axis=0).values
    calm = (WS == 0) | np.isnan(WS)
    vs = -WS * np.cos(np.radians(WD))
    match = np.zeros_like(calm)
    for nm, a, b, v in INFLOW:
        x = A[nm].reindex(IDX); ok = ((x.ws >= v) & in_range(x.wd, a, b)).values; d = x.wd.values
        match |= ok[:, None] & (angdiff(WD, d[:, None]) <= 45)
    W = match & ~calm & np.isfinite(dep)
    C = ~W & (calm | (vs <= 0)) & np.isfinite(dep)
    rows = []
    n = len(names)
    for k, t in enumerate(IDX):
        w, c, d = W[k], C[k], dep[k]
        if not w.any() or not c.any():
            continue
        i, j = E[:, 0], E[:, 1]
        e1 = w[i] & c[j] & (d[i] - d[j] >= dt_pair)          # i が暖かい側
        e2 = w[j] & c[i] & (d[j] - d[i] >= dt_pair)          # j が暖かい側
        if not (e1.any() or e2.any()):
            continue
        cw = components(n, E, w); cc = components(n, E, c)
        wsrc = set(cw[w & (lat <= LAT_WARM)]); csrc = set(cc[c & (lat >= LAT_COLD)])
        warm_end = np.r_[i[e1], j[e2]]; cold_end = np.r_[j[e1], i[e2]]
        ok = np.array([cw[a] in wsrc and cc[b] in csrc for a, b in zip(warm_end, cold_end)], bool)
        if not ok.any():
            continue
        stn = np.unique(np.r_[warm_end[ok], cold_end[ok]])
        mid = (lat[warm_end[ok]] + lat[cold_end[ok]]) / 2
        dT = (d[warm_end[ok]] - d[cold_end[ok]])
        rows.append(dict(t=t, n_stn=len(stn), n_edge=int(ok.sum()), lat=mid.mean(), dT=dT.mean(),
                         stations=' '.join(names[x] for x in stn)))
    H = pd.DataFrame(rows)
    F = H[H.n_stn >= nmin].copy()
    grp = (F.t.diff() > pd.Timedelta('2h')).cumsum()
    ev = []
    for g, x in F.groupby(grp.values):
        a, b = x.t.min(), x.t.max()
        if (b - a) / pd.Timedelta('1h') + 1 >= dur:
            ev.append(dict(start=a, end=b, dur=int((b - a) / pd.Timedelta('1h')) + 1, n_hours=len(x),
                           max_stn=x.n_stn.max(), lat_mean=x.lat.mean(), lat_range=x.lat.max() - x.lat.min(), dT=x.dT.mean()))
    return H, pd.DataFrame(ev)


if __name__ == '__main__':
    A = pickle.load(open(sys.argv[1], 'rb')); D = sys.argv[3]
    st = pd.read_csv(sys.argv[2]); st = st[st['標高(m)'] < 150]
    H, EV = detect(A, st)
    H.to_csv(f'{D}/fujibe_plus_hours.csv', index=False)
    P = pd.read_csv(f'{D}/fujibe_passages.csv', parse_dates=['t'])
    SP = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end'])
    cls = pd.read_csv(f'{D}/speed_events.csv').set_index('event')['class']
    BE = pd.read_csv(f'{D}/nm_events_base.csv'); BE['start'] = pd.to_datetime(BE.start + ':00'); BE['end'] = pd.to_datetime(BE.end + ':00')
    ov = lambda X, a, b: ((X.start <= b) & (X.end >= a))
    EV['n_warm_pass'] = [P[(P.t >= r.start) & (P.t <= r.end) & (P.sign > 0)].station.nunique() for r in EV.itertuples()]
    EV['fujibe8'] = (EV.n_warm_pass >= 8).astype(int)
    EV['grid_base'] = [int(ov(BE, r.start, r.end).any()) for r in EV.itertuples()]
    EV['grid_distinct'] = [int(ov(SP, r.start, r.end).any()) for r in EV.itertuples()]
    EV.to_csv(f'{D}/fujibe_plus_events.csv', index=False)
    SP['found'] = [int(ov(EV, r.start, r.end).any()) for r in SP.itertuples()]
    SP['class'] = SP.event.map(cls).fillna('none')
    L = ['# 藤部 (1992) + α(地点の状態の境目)の試作結果(11〜3月、2009/10〜2024/25)', '',
         f'条件: 境目の気温偏差の差 {DT_PAIR} ℃以上、辺 {EDGE_KM:.0f} km以下、境目の地点 {NMIN} 以上、{DUR} 時間以上。'
         f'暖かい側は北緯{LAT_WARM}°以南、冷たい側は北緯{LAT_COLD}°以北の地点とつながること。', '',
         f'- 事例: {len(EV)}(1冬 {len(EV) / 16:.1f})。継続時間の中央値 {EV.dur.median():.0f} 時間、6時間以上 {(EV.dur >= 6).mean() * 100:.0f}%。',
         f'- 藤部の「気温が上がる通過」が8地点以上ある事例: {EV.fujibe8.mean() * 100:.0f}%(残りは通過の少ない = 停滞・ゆっくりした前線)。',
         f'- 格子法(統計350事例)と重なる: {EV.grid_base.mean() * 100:.0f}%。明瞭な前線129事例と重なる: {EV.grid_distinct.mean() * 100:.0f}%。',
         f'- 明瞭な前線129事例のうち、この方法でも検出: {SP.found.mean() * 100:.0f}%('
         + '、'.join(f"{ {'stationary': '停滞', 'middle': '中間', 'moving': '移動', 'none': '分類外'}[k]} {g.found.mean() * 100:.0f}%"
                    for k, g in SP.groupby('class')) + ')。',
         '- 月別: ' + '、'.join(f'{m}月 {c}' for m, c in EV.start.dt.month.value_counts().reindex([11, 12, 1, 2, 3]).fillna(0).astype(int).items()),
         '- 開始時刻: ' + '、'.join(f'{h}〜{h + 5}時 {c}' for h, c in (EV.start.dt.hour // 6 * 6).value_counts().reindex([0, 6, 12, 18]).fillna(0).astype(int).items()),
         '', '## 2023/24冬の事例', '', '| 期間 | 時間 | 最大地点数 | 平均緯度 | 緯度の幅 | 藤部の通過(上昇) | 格子法 |', '|---|---|---|---|---|---|---|']
    y = EV[(EV.start >= '2023-11-01') & (EV.start < '2024-04-01')]
    L += [f'| {r.start:%m-%d %H}〜{r.end:%m-%d %H}時 | {r.dur} | {r.max_stn} | {r.lat_mean:.2f} | {r.lat_range:.2f} | {r.n_warm_pass} | '
          f"{'明瞭' if r.grid_distinct else ('統計' if r.grid_base else '')} |" for r in y.itertuples()]
    # 組み合わせ: 藤部型の候補(通過8地点以上)のうち、期間中に境目が8地点以上の時刻があるもの(目視の確認 (h) の代わり) + 状態の境目の事例
    C = pd.read_csv(f'{D}/fujibe_candidates.csv', parse_dates=['start', 'end']); C = C[C.sign > 0].copy()
    C['max_boundary'] = [H[(H.t >= r.start) & (H.t <= r.end)].n_stn.max() for r in C.itertuples()]
    C['max_boundary'] = C.max_boundary.fillna(0).astype(int)
    Ck = C[C.max_boundary >= NMIN]
    U = pd.concat([Ck[['start', 'end']].assign(src='passage'), EV[['start', 'end']].assign(src='boundary')]).sort_values('start')
    mg = []
    for r in U.itertuples():
        if mg and r.start <= mg[-1]['end'] + pd.Timedelta('1h'):
            mg[-1]['end'] = max(mg[-1]['end'], r.end); mg[-1]['src'] |= {r.src}
        else:
            mg.append(dict(start=r.start, end=r.end, src={r.src}))
    M = pd.DataFrame(mg); M['src'] = M.src.map(lambda x: '+'.join(sorted(x)))
    M.to_csv(f'{D}/fujibe_plus_combined_events.csv', index=False)
    SP['found_comb'] = [int(ov(M, r.start, r.end).any()) for r in SP.itertuples()]
    L += ['', '## 組み合わせ(藤部の通過の候補で境目のあるもの + 状態の境目の事例)', '',
          f'- 藤部型の候補(上昇)のうち、期間中に境目が{NMIN}地点以上の時刻があるもの: {len(Ck)} / {len(C)}。',
          f'- 組み合わせた事例: {len(M)}(1冬 {len(M) / 16:.1f})。内訳: ' + '、'.join(f'{k} {v}' for k, v in M.src.value_counts().items()),
          f'- 明瞭な前線129事例のうち検出: {SP.found_comb.mean() * 100:.0f}%(' + '、'.join(
              f"{ {'stationary': '停滞', 'middle': '中間', 'moving': '移動', 'none': '分類外'}[k]} {g.found_comb.mean() * 100:.0f}%" for k, g in SP.groupby('class')) + ')。',
          '', '| 期間 | 由来 |', '|---|---|']
    y = M[(M.start >= '2023-11-01') & (M.start < '2024-04-01')]
    L += [f'| {r.start:%m-%d %H}〜{r.end:%m-%d %H}時 | {r.src} |' for r in y.itertuples()]
    open(f'{D}/fujibe_plus_summary.md', 'w').write('\n'.join(L)); print('\n'.join(L))
