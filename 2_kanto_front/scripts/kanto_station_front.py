"""地点の観測値だけで局地前線を検出する(簡単版)。補間は使わない。停滞する前線も拾う。

【条件】(標高150 m未満の56地点、毎時)
  1. 南寄りの風(南北の風の成分 > 0)の地点を「暖かい側」、北寄りの風か静穏の地点を「冷たい側」とする。
  2. となり合う地点(ドロネー三角形の辺、40 km以下)の暖かい側と冷たい側の組で、暖かい側が DT(4 ℃)以上高ければ「境目」。
  3. 暖かい側は、暖かい側の地点だけをたどって南の海岸(北緯35.45°以南)とつながり、
     冷たい側は、冷たい側の地点だけをたどって内陸北部(北緯36.0°以北)とつながること(閉じた冷気だまりを除く)。
  4. 境目に関わる地点が8以上の時刻が3時間以上続けば1事例(1時間の途切れは可)。
  4 ℃は、となりの地点(約20 km)で、格子法の温度傾度の上位5%(21.7 ℃/100 km)とほぼ同じ差。
出力: <data>/station_front_hours.csv、station_front_events.csv、station_front_summary.md(条件を変えた比較を含む)
使い方: python3 kanto_station_front.py <hourly.pkl> <stations.csv> <data>
"""
import sys, pickle, math
import numpy as np, pandas as pd
from scipy.spatial import Delaunay
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

KX = 111.2 * math.cos(math.radians(36)); KY = 111.2
EDGE_KM, LAT_WARM, LAT_COLD = 40.0, 35.45, 36.0
DEF = dict(dT=4.0, nmin=8, dur=3)


def components(n, edges, keep):
    e = edges[keep[edges[:, 0]] & keep[edges[:, 1]]]
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    return connected_components(g, directed=False)[1]


class Data:
    def __init__(self, A, st):
        self.names = [n for n in st['地点名'] if n in A]; s = st.set_index('地点名').loc[self.names]
        self.lat = s['緯度'].values; xy = np.c_[(s['経度'].values - 140) * KX, (self.lat - 36) * KY]
        E = set()
        for a, b, c in Delaunay(xy).simplices:
            for i, j in ((a, b), (b, c), (a, c)):
                E.add((min(i, j), max(i, j)))
        E = np.array(sorted(E)); self.E = E[np.hypot(*(xy[E[:, 0]] - xy[E[:, 1]]).T) <= EDGE_KM]
        idx = pd.date_range('2009-11-01', '2025-03-31 23:00', freq='h'); self.idx = idx[idx.month.isin([11, 12, 1, 2, 3])]
        get = lambda k: pd.DataFrame({n: A[n][k] for n in self.names}).reindex(self.idx).values
        self.T, ws, wd = get('temp'), get('ws'), get('wd')
        vs = -ws * np.cos(np.radians(wd)); calm = (ws == 0) | np.isnan(ws); ok = np.isfinite(self.T)
        self.W = ~calm & (vs > 0) & ok; self.C = (calm | (vs <= 0)) & ok


def detect(D, dT=4.0, nmin=8, dur=3):
    i, j = D.E[:, 0], D.E[:, 1]; n = len(D.names); rows = []
    for k, t in enumerate(D.idx):
        w, c, T = D.W[k], D.C[k], D.T[k]
        e1 = w[i] & c[j] & (T[i] - T[j] >= dT); e2 = w[j] & c[i] & (T[j] - T[i] >= dT)
        if not (e1.any() or e2.any()):
            continue
        we = np.r_[i[e1], j[e2]]; ce = np.r_[j[e1], i[e2]]
        cw = components(n, D.E, w); cc = components(n, D.E, c)
        ws_ = set(cw[w & (D.lat <= LAT_WARM)]); cs_ = set(cc[c & (D.lat >= LAT_COLD)])
        ok = np.array([cw[a] in ws_ and cc[b] in cs_ for a, b in zip(we, ce)], bool)
        if not ok.any():
            continue
        we, ce = we[ok], ce[ok]; stn = np.unique(np.r_[we, ce])
        rows.append(dict(t=t, n_stn=len(stn), lat=((D.lat[we] + D.lat[ce]) / 2).mean(), dT=(T[we] - T[ce]).mean(),
                         stations=' '.join(D.names[x] for x in stn)))
    H = pd.DataFrame(rows); F = H[H.n_stn >= nmin]
    grp = (F.t.diff() > pd.Timedelta('2h')).cumsum(); ev = []
    for _, x in F.groupby(grp.values):
        a, b = x.t.min(), x.t.max(); d = int((b - a) / pd.Timedelta('1h')) + 1
        if d >= dur:
            ev.append(dict(start=a, end=b, dur=d, max_stn=x.n_stn.max(), lat_mean=x.lat.mean(), lat_range=x.lat.max() - x.lat.min(), dT=x.dT.mean()))
    return H, pd.DataFrame(ev)


def evaluate(EV, SP, LB):
    ov = lambda a, b: ((EV.start <= b) & (EV.end >= a)).any()
    f = np.array([ov(r.start, r.end) for r in SP.itertuples()])
    lb = LB[LB.label != 'front_weak'].drop_duplicates('date')
    g = np.array([ov(r.d, r.d + pd.Timedelta('23h')) for r in lb.itertuples()])
    fr, nf = (lb.label == 'front').values, (lb.label == 'not_front').values
    return dict(n=len(EV), per_winter=round(len(EV) / 16, 1), clear129=f'{f.mean() * 100:.0f}%',
                stationary=f"{f[(SP['class'] == 'stationary').values].mean() * 100:.0f}%",
                front_days=f'{g[fr].sum()}/{fr.sum()}', not_front_days=f'{g[nf].sum()}/{nf.sum()}',
                missed=' '.join(d[5:] for d in lb.date[fr & ~g]), false=' '.join(d[5:] for d in lb.date[nf & g]))


if __name__ == '__main__':
    A = pickle.load(open(sys.argv[1], 'rb')); OUT = sys.argv[3]
    st = pd.read_csv(sys.argv[2]); st = st[st['標高(m)'] < 150]
    D = Data(A, st)
    SP = pd.read_csv(f'{OUT}/speed_spans.csv', parse_dates=['start', 'end'])
    SP['class'] = SP.event.map(pd.read_csv(f'{OUT}/speed_events.csv').set_index('event')['class']).fillna('none')
    LB = pd.read_csv(f'{OUT}/front_event_labels.csv'); LB['d'] = pd.to_datetime(LB.date.str[:10])
    H, EV = detect(D, **DEF)
    H.to_csv(f'{OUT}/station_front_hours.csv', index=False); EV.to_csv(f'{OUT}/station_front_events.csv', index=False)
    rows = []
    for dT in (3.0, 4.0, 5.0):
        for dur in (3, 6):
            r = evaluate(detect(D, dT=dT, dur=dur)[1], SP, LB); rows.append(dict(dT=dT, dur=dur, **r))
    R = pd.DataFrame(rows)
    L = ['# 地点の観測値だけによる局地前線の検出(簡単版、11〜3月、2009/10〜2024/25)', '',
         '条件: 南寄りの風 = 暖かい側、北寄りか静穏 = 冷たい側。となりの地点(40 km以下)で暖かい側が4 ℃以上高ければ境目。'
         '暖かい側は南の海岸(35.45°N以南)、冷たい側は内陸北部(36.0°N以北)と同じ側の地点だけでつながる。境目の地点8以上が3時間以上。', '',
         f'- 事例: {len(EV)}(1冬 {len(EV) / 16:.1f})。継続時間の中央値 {EV.dur.median():.0f} 時間。',
         '- 月別: ' + '、'.join(f'{m}月 {c}' for m, c in EV.start.dt.month.value_counts().reindex([11, 12, 1, 2, 3]).fillna(0).astype(int).items()),
         '- 開始時刻: ' + '、'.join(f'{h}〜{h + 5}時 {c}' for h, c in (EV.start.dt.hour // 6 * 6).value_counts().reindex([0, 6, 12, 18]).fillna(0).astype(int).items()),
         '', '## 条件を変えた比較(明瞭な前線129事例の検出、2023/24冬12〜2月の目視の判断との照合)', '',
         '| 気温差 | 継続 | 事例 | 1冬 | 明瞭な前線 | うち停滞 | 前線の日 | 前線でない日 | 落とした日 | 拾った前線でない日 |', '|---|---|---|---|---|---|---|---|---|---|']
    L += [f'| {r.dT:.0f} ℃ | {r.dur} h | {r.n} | {r.per_winter} | {r.clear129} | {r.stationary} | {r.front_days} | {r.not_front_days} | {r.missed} | {r.false} |'
          for r in R.itertuples()]
    open(f'{OUT}/station_front_summary.md', 'w').write('\n'.join(L)); print('\n'.join(L))
