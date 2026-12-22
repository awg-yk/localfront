"""暖かい側が東風か西風のために、今の条件(南風成分の差 ≥ 2 m/s)で検出されない前線があるかを調べる。

対象: 16冬(2009/10〜2024/25)の11〜3月で、温度傾度が上位5%以上・長さ50 km以上の線がある時刻(風の条件は見ない)。
各線について、両側(±15 km)の平均の風を求め(kanto_grid.front_runs の wu, wv, cu, cv)、次のように分ける。
  あわせて、線に直角な向きの収束(conv)と、線の向き(az: 0° = 南北向き、90° = 東西向き)も保存する(kanto_ns_front.py で使う)。
  暖かい側の風向: 風が吹いてくる向きで 北(315〜45°)・東(45〜135°)・南(135〜225°)・西(225〜315°)。1 m/s 未満は「弱い」。
  風向の変化あり: 両側とも 1 m/s 以上で、両側の風向の違いが 90°以上。
「見逃し候補」= 今の条件を満たさない線(dv < 2)のうち、暖かい側が東風か西風で、風向の変化がある線。
  その線がある時刻が3時間以上続き(1時間の途切れは可)、今の条件の事例と重ならないものを「見逃し候補の事例」にする。
出力: <data>/ew_warm_lines.csv(線ごと)、ew_warm_events.csv(見逃し候補の事例)、ew_warm_summary.md
使い方: python3 kanto_ew_warm.py <hourly.pkl> <stations.csv> <data>
"""
import sys, pickle
import numpy as np, pandas as pd
from multiprocessing import Pool
import kanto_grid as K
from kanto_common import load_stations
from kanto_grid_cells import event_spans


def hours_job(hs):
    names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy); out = []
    for t in hs:
        T = np.array([A[n].temp.get(t, np.nan) for n in names]); ws = np.array([A[n].ws.get(t, np.nan) for n in names])
        wd = np.array([A[n].wd.get(t, np.nan) for n in names])
        V = -ws * np.cos(np.radians(wd)); U = -ws * np.sin(np.radians(wd)); V[ws == 0] = 0; U[ws == 0] = 0
        G, TFP, nx, ny = K.gradients(K.interp(xy, T, mask))
        for r in K.front_runs(G, TFP, nx, ny, K.interp(xy, V, mask), THR, 50, U=K.interp(xy, U, mask)):
            p = r['xy'] - r['xy'].mean(0); ev = np.linalg.eigh(p.T @ p)[1][:, -1]      # 線の主な向き(x=東, y=北 [km])
            out.append(dict(t=t, len=r['len_km'], G=r['G_mean'], dv=r['dv'], lat=r['lat'], lon=r['lon'],
                            wu=r['wu'], wv=r['wv'], cu=r['cu'], cv=r['cv'], conv=r['conv'],
                            az=float(np.degrees(np.arctan2(ev[0], ev[1])) % 180)))   # 0 = 南北向きの線、90 = 東西向きの線
    return out


def sector(u, v):
    """風が吹いてくる向き(度)を4方位に。風は (u, v) に向かって吹くので、来る向きは逆。"""
    if np.hypot(u, v) < 1: return '弱い'
    d = (np.degrees(np.arctan2(-u, -v)) + 360) % 360
    return '北' if d >= 315 or d < 45 else '東' if d < 135 else '南' if d < 225 else '西'


A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); D = sys.argv[3]
R = np.load(f'{D}/nm_runs.npz'); THR = float(R['thrs'][1])
if __name__ == '__main__':
    r = pd.DataFrame({k: R[k] for k in ('t', 'k', 'len')}); r['t'] = pd.to_datetime(r.t)
    hrs = sorted(r[(r.k == 1) & (r.len >= 50) & r.t.dt.month.isin([11, 12, 1, 2, 3])].t.unique())
    print('時刻', len(hrs), flush=True)
    chunks = [hrs[i::16] for i in range(16)]
    import os
    cache = f'{D}/ew_warm_lines.csv'
    if os.path.exists(cache) and '--redo' not in sys.argv:
        L = pd.read_csv(cache, parse_dates=['t'])[['t', 'len', 'G', 'dv', 'lat', 'lon', 'wu', 'wv', 'cu', 'cv', 'conv', 'az']]
    else:
        with Pool(4) as p: L = pd.DataFrame([x for o in p.map(hours_job, chunks) for x in o])
        L.round(3).to_csv(cache, index=False)
    L['warm'] = [sector(u, v) for u, v in zip(L.wu, L.wv)]; L['cold'] = [sector(u, v) for u, v in zip(L.cu, L.cv)]
    sw, sc = np.hypot(L.wu, L.wv), np.hypot(L.cu, L.cv)
    L['ang'] = np.degrees(np.arccos(np.clip((L.wu * L.cu + L.wv * L.cv) / (sw * sc), -1, 1)))
    L['wshift'] = (sw >= 1) & (sc >= 1) & (L.ang >= 90)
    L['now'] = L.dv >= 2
    L['cand'] = (~L.now) & L.warm.isin(['東', '西']) & L.wshift
    L.round(3).to_csv(f'{D}/ew_warm_lines.csv', index=False)
    IDX = pd.date_range('2009-11-01 01:00', '2025-04-01 00:00', freq='h'); INW = IDX.month.isin([11, 12, 1, 2, 3])
    nowE = pd.read_csv(f'{D}/nm_events_base.csv', parse_dates=['start', 'end'])
    sp = event_spans(pd.Series(IDX.isin(L[L.cand].t.unique()) & INW, index=IDX), 3, 1)
    E = pd.DataFrame(sp, columns=['start', 'end'])
    E['overlap_now'] = [((nowE.start <= b) & (nowE.end >= a)).any() for a, b in zip(E.start, E.end)]
    rows = []
    for a, b in zip(E.start, E.end):
        x = L[L.cand & (L.t >= a) & (L.t <= b)]
        rows.append(dict(dur=int((b - a) / pd.Timedelta('1h')) + 1, warm=x.warm.mode()[0], cold=x.cold.mode()[0],
                         dv=round(x.dv.median(), 1), ang=round(x.ang.median()), G=round(x.G.median(), 1),
                         lat=round(np.average(x.lat, weights=x.len), 2), lon=round(np.average(x.lon, weights=x.len), 2),
                         start_hour=a.hour))
    E = pd.concat([E, pd.DataFrame(rows)], axis=1)
    E.assign(start=E.start.dt.strftime('%Y-%m-%d %H'), end=E.end.dt.strftime('%Y-%m-%d %H')).to_csv(f'{D}/ew_warm_events.csv', index=False)
    # まとめ
    def tab(df):
        return df.groupby('warm').size().reindex(['北', '東', '南', '西', '弱い']).fillna(0).astype(int)
    M = ['# 暖かい側が東風・西風で見逃している前線はあるか', '',
         f'16冬の11〜3月、上位5%({THR} ℃/100 km)・50 km以上の線 {len(L)} 本(時刻 {L.t.nunique()})。両側 ±15 km の平均の風で分けた。', '',
         '## 暖かい側の風向(線の本数)', '', '| 暖かい側 | すべての線 | 今の条件を満たす線 | 満たさない線 | 満たさず、風向の変化(両側1 m/s以上で90°以上)がある線 |', '|---|---|---|---|---|']
    a1, a2, a3, a4 = tab(L), tab(L[L.now]), tab(L[~L.now]), tab(L[~L.now & L.wshift])
    for k in a1.index: M.append(f'| {k} | {a1[k]} | {a2[k]} | {a3[k]} | {a4[k]} |')
    x = E[~E.overlap_now]
    M += ['', '## 見逃し候補の事例(暖かい側が東風か西風、風向の変化あり、今の条件を満たさない線が3時間以上)', '',
          f'事例 {len(E)}(1冬 {len(E) / 16:.1f})。そのうち今の条件の事例と重ならないもの {len(x)}(1冬 {len(x) / 16:.1f})。',
          f'重ならないものの内訳: 暖かい側 東 {(x.warm == "東").sum()}・西 {(x.warm == "西").sum()}。継続時間の中央値 {x.dur.median():.0f} 時間。'
          f'開始時刻 18〜5時 {((x.start_hour >= 18) | (x.start_hour < 6)).mean() * 100:.0f}%。',
          f'平均の位置の中央値 {x.lat.median():.2f}N {x.lon.median():.2f}E。', '']
    lab = pd.read_csv(f'{D}/front_event_labels.csv'); lab['d'] = pd.to_datetime(lab.date, errors='coerce').dt.date
    w = x[(x.start >= '2023-11-01') & (x.start < '2024-04-01')]
    days = {d.date() for a, b in zip(w.start, w.end) for d in pd.date_range(a.normalize(), b.normalize())}
    M += ['目視の日(2023/24冬)との重なり: ' + '、'.join(f'{d}({l})' for d, l in zip(lab.d, lab.label) if d in days) if days & set(lab.d) else '目視の日(2023/24冬)との重なり: なし', '',
          '## 2023/24冬の見逃し候補の事例(今の条件の事例と重ならないもの)', '', w.assign(start=w.start.dt.strftime('%m-%d %H'), end=w.end.dt.strftime('%m-%d %H')).drop(columns='overlap_now').to_string(index=False)]
    open(f'{D}/ew_warm_summary.md', 'w').write('\n'.join(M)); print('\n'.join(M))
