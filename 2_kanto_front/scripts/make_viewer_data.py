"""局地前線の事例ビューア(2_kanto_front/viewer/index.html)用のデータを作る。

速度の解析の事例(kanto_speed.py の speed_spans.csv、129事例)について、事例の3時間前から3時間後までの1時間ごとに
  - 格子(0.05°)の気温(格子法と同じ薄板スプライン補間。観測点から遠い格子は空)
  - 59地点の気温・風向・風速
  - 前線ライン: 温度傾度が上位3%(24.6 ℃/100 km)以上で 20 km 以上続く線。
    事例の条件(長さ50 km以上・風の差2 m/s以上)を満たす線は ok=1(ビューアで太い黒線)、満たさない線は ok=0(細い点線)
  - その時刻の前線の速度(kanto_speed_summary.py と同じ3時間の移動平均、冷たい側へ進むと正)
を、事例ごとの JSON(ev_<No>.json)にする。背景の地図(地理院タイル 淡色地図、ズーム10)をつないだ map.jpg と、
事例の一覧 events.json も書く。
使い方: python3 make_viewer_data.py <hourly.pkl> <stations.csv> <data> <出力フォルダ> <地理院タイルのキャッシュ>
"""
import sys, os, json, pickle
import numpy as np, pandas as pd
from multiprocessing import Pool
from PIL import Image
import kanto_grid as K
from kanto_common import load_stations
from kanto_grid_cells_gsi import tile_xy, get_tile, Z, LON0, LON1, LAT0, LAT1

PAD = 3


def frame(t):
    T = np.array([A[n].temp.get(t, np.nan) for n in names]); ws = np.array([A[n].ws.get(t, np.nan) for n in names])
    wd = np.array([A[n].wd.get(t, np.nan) for n in names]); Vs = -ws * np.cos(np.radians(wd)); Vs[ws == 0] = 0.0
    F = K.interp(xy, T, mask); G, TFP, nx, ny = K.gradients(F); V = K.interp(xy, Vs, mask)
    lines = []
    for r in K.front_runs(G, TFP, nx, ny, V, THR, 20):
        p = r['xy']; lon = p[:, 0] / K.KX + 140; lat = p[:, 1] / K.KY + 36
        ok = int(r['len_km'] >= 50 and r['dv'] >= 2)
        lines.append(dict(ok=ok, len=round(r['len_km']), dv=round(r['dv'], 1), G=round(r['G_mean']),
                          p=[[round(a, 3), round(b, 3)] for a, b in zip(lon[::2], lat[::2])] + [[round(lon[-1], 3), round(lat[-1], 3)]]))
    g = F[mask]
    q = lambda a, s=10: [None if not np.isfinite(v) else int(round(v * s)) for v in a]
    return dict(t=t.strftime('%Y-%m-%d %H:%M'), g=q(g), T=q(T), ws=q(ws), wd=[None if not np.isfinite(v) else int(v) for v in wd], lines=lines)


def init(a, b, c):
    global A, names, xy, mask, THR
    A = pickle.load(open(a, 'rb')); S = load_stations(b); names = [n for n in S if n in A]
    xy = K.station_xy(S, names); mask = K.make_mask(xy); THR = c


if __name__ == '__main__':
    PK, SC, D, O, CACHE = sys.argv[1:6]; os.makedirs(O, exist_ok=True)
    THR0 = float(np.load(f'{D}/nm_runs.npz')['thrs'][2])
    init(PK, SC, THR0)
    S = load_stations(SC)
    # 背景の地図
    x0, y1 = tile_xy(LON0, LAT0); x1, y0 = tile_xy(LON1, LAT1); tx0, tx1, ty0, ty1 = int(x0), int(x1), int(y0), int(y1)
    img = Image.new('RGB', ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256))
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1): img.paste(get_tile(Z, tx, ty, CACHE), ((tx - tx0) * 256, (ty - ty0) * 256))
    img.save(f'{O}/map.jpg', quality=85, optimize=True)
    gy, gx = np.where(mask)
    meta = dict(zoom=Z, tx0=tx0, ty0=ty0, w=img.width, h=img.height, thr=round(THR0, 1),
                lon=K.LON.tolist(), lat=K.LAT.tolist(), cells=[[int(i), int(j)] for i, j in zip(gy, gx)],
                st=[dict(n=n, lon=S[n][1], lat=S[n][0]) for n in names])
    # 事例
    SP = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end'])
    EV = pd.read_csv(f'{D}/speed_events.csv').set_index('event')
    H = pd.read_csv(f'{D}/speed_hourly.csv', parse_dates=['t']); sp = H[H.speed.notna()].sort_values(['event', 't'])
    sp['v3'] = sp.groupby('event').speed.transform(lambda x: x.rolling(3, center=True, min_periods=2).mean())
    events, jobs = [], []
    for r in SP.itertuples():
        e = EV.loc[r.event] if r.event in EV.index else None
        events.append(dict(id=int(r.event), start=r.start.strftime('%Y-%m-%d %H:%M'), end=r.end.strftime('%Y-%m-%d %H:%M'),
                           dur=int((r.end - r.start) / pd.Timedelta('1h')) + 1,
                           cls=(e['class'] if e is not None else 'none'), act=(round(float(e['activity']), 1) if e is not None else None)))
        hrs = pd.date_range(r.start - pd.Timedelta(f'{PAD}h'), r.end + pd.Timedelta(f'{PAD}h'), freq='h')
        jobs.append((r.event, hrs, {t.strftime('%Y-%m-%d %H:%M'): round(float(v), 1) for t, v in sp[sp.event == r.event][['t', 'v3']].itertuples(index=False)}))
    meta['events'] = events
    json.dump(meta, open(f'{O}/events.json', 'w'), ensure_ascii=False, separators=(',', ':'))
    allh = sorted({t for _, hrs, _ in jobs for t in hrs})
    with Pool(4, initializer=init, initargs=(PK, SC, THR0)) as pool:
        fr = dict(zip(allh, pool.map(frame, allh, chunksize=8)))
    for e, hrs, v3 in jobs:
        frames = []
        for t in hrs:
            f = dict(fr[t]); f['in'] = int(SP.start[e] <= t <= SP.end[e]); f['v'] = v3.get(f['t']); frames.append(f)
        json.dump(dict(id=int(e), frames=frames), open(f'{O}/ev_{e}.json', 'w'), separators=(',', ':'))
    print('事例', len(jobs), '時刻', len(allh), '地図', img.size)
