"""局地前線の事例ビューア(2_kanto_front/viewer/index.html)用のデータを作る。

速度の解析の事例(kanto_speed.py の speed_spans.csv、234事例。事例の作成は make_viewer_events.py から呼ぶ)について、事例の3時間前から3時間後までの1時間ごとに
  - 格子(0.05°)の気温(格子法と同じ薄板スプライン補間。観測点から遠い格子は空)
  - 60地点の気温・風向・風速
  - 前線ライン: 温度傾度が上位20%(13.0 ℃/100 km)以上で 20 km 以上続く線。
    事例の条件(長さ50 km以上・暖気側の海からの風1.5 m/s以上)を満たす線は ok=1(ビューアで太い黒線)、満たさない線は ok=0(細い点線)
  - 前線ラインを海岸の方向へ延ばした線(iso): kanto_extend.py の方法(黒線の気温の等温線を、温度傾度が冬の中央値
    6.8 ℃/100 km を下回るところか、補間した範囲の端(ほぼ海岸)までたどる)
  - 同じ線(TFP=0)のうち、温度傾度が上位10%(17.4 ℃/100 km)以上の部分(weak)。上位5%の線が途中で弱まって切れているところが
    つながって見えるよう、ビューアで細い灰色の線として下に描く(検出の条件には使わない)
  - その時刻の前線の速度(kanto_speed_summary.py と同じ3時間の移動平均、冷たい側へ進むと正)
  - 藤部 (1992) の通過の条件 (a)〜(g) を満たした地点(kanto_fujibe.py の fujibe_passages.csv)。その時刻に通過した地点と、気温が上がったか下がったか
  - ウィンドプロファイラ(熊谷・水戸・勝浦)の高さ別の風(約300〜2900 m、291 m ごと)。正時までの20分間(3回)の平均で、
    品質の記号が 128 の値だけ。変換済みの年(data/windprofiler/wp_*.csv.gz)の事例だけ入る。地上の風は同じ地点のアメダス。
を、事例ごとの JSON(ev_<No>.json)にする。背景の地図(地理院タイル 淡色地図、ズーム10)をつないだ map.jpg と、
事例の一覧 events.json も書く。
使い方: python3 make_viewer_data.py <hourly.pkl> <stations.csv> <data> <出力フォルダ> <地理院タイルのキャッシュ>
"""
import sys, os, json, pickle, glob
import numpy as np, pandas as pd
from multiprocessing import Pool
from PIL import Image
from kanto_profile_events import is_boso
import contourpy
import kanto_grid as K
from kanto_extend import extend
from kanto_common import load_stations
from kanto_grid_cells_gsi import tile_xy, get_tile, Z, LON0, LON1, LAT0, LAT1

PAD = 3
L_OK = 50   # 黒い太線にする長さ(km)


def clean(x):
    """JSON に NaN を書かない(ブラウザが読めない)。NaN は null にする。"""
    if isinstance(x, float) and not np.isfinite(x): return None
    if isinstance(x, dict): return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list): return [clean(v) for v in x]
    return x
WPST = [('kumagaya', '熊谷'), ('mito', '水戸'), ('katsuura', '勝浦')]
WPH = [291 * k for k in range(1, 11)]


def load_wp(D, hours):
    """必要な時刻だけ、地点×高さ×時刻の u, v(m/s)を読む。"""
    hs = pd.DatetimeIndex(sorted(hours)); out = []
    for f in sorted(glob.glob(f'{D}/windprofiler/wp_*.csv.gz')):
        y = int(f[-11:-7])
        if not ((hs.year == y) | (hs.year == y + 1)).any(): continue
        w = pd.read_csv(f, parse_dates=['time'], usecols=['time', 'station', 'height_m', 'u', 'v', 'qc'])
        w = w[(w.qc == 128) & w.u.notna() & w.v.notna() & (w.height_m <= WPH[-1] + 300)]
        w['hour'] = w.time.dt.ceil('h'); w = w[((w.hour - w.time) <= pd.Timedelta('20min')) & w.hour.isin(hs)]
        g = w.groupby(['station', 'hour', 'height_m'])[['u', 'v']].mean()
        if set(g.index.get_level_values('height_m')) <= set(WPH):
            out.append(g.reorder_levels(['station', 'height_m', 'hour'])); continue
        # 2013年までは高さの段が 394, 690, 985 m … と違う。WPH の高さに線形補間する(範囲の外へは延ばさない)
        rows = []
        for (st, h), x in g.groupby(level=['station', 'hour']):
            z = x.index.get_level_values('height_m').values
            for zz in WPH:
                if z[0] <= zz <= z[-1]:
                    rows.append((st, zz, h, np.interp(zz, z, x.u.values), np.interp(zz, z, x.v.values)))
        if rows: out.append(pd.DataFrame(rows, columns=['station', 'height_m', 'hour', 'u', 'v']).set_index(['station', 'height_m', 'hour']))
    if not out: return None
    s = pd.concat(out); return s[~s.index.duplicated()]



WLEV = (K.WIND_MIN, 3.0, 5.0)   # 風の成分の等値線 [m/s]。1.5 が前線ラインの条件の値


def wind_contours(Z):
    """格子の風の成分 Z(北・東へ向かう向きを正にそろえたもの)の等値線。[{v: 値, p: [[経度, 緯度], …]}, …]"""
    c = contourpy.contour_generator(K.LON, K.LAT, np.ma.masked_invalid(Z), name='serial', corner_mask=True); o = []
    for v in WLEV:
        for s in c.lines(v):
            if len(s) >= 4: o.append(dict(v=v, p=[[round(float(a), 3), round(float(b), 3)] for a, b in s]))
    return o


def frame(t):
    T = np.array([A[n].temp.get(t, np.nan) for n in names]); ws = np.array([A[n].ws.get(t, np.nan) for n in names])
    wd = np.array([A[n].wd.get(t, np.nan) for n in names]); Vs = -ws * np.cos(np.radians(wd)); Vs[ws == 0] = 0.0
    Us = -ws * np.sin(np.radians(wd)); Us[ws == 0] = 0.0
    F = K.interp(xy, T, mask); G, TFP, nx, ny = K.gradients(F); V = K.interp(xy, Vs, mask); U = K.interp(xy, Us, mask)
    lines = []
    for r in K.front_runs(G, TFP, nx, ny, V, THR, 20, U=U):
        p = r['xy']; lon = p[:, 0] / K.KX + 140; lat = p[:, 1] / K.KY + 36
        ok = int(r['len_km'] >= L_OK and K.wind_ok(r) and not is_boso(p))
        lines.append(dict(ok=ok, len=round(r['len_km']), dv=round(r['dv'], 1), de=round(r['de'], 1), G=round(r['G_mean']),
                          p=[[round(a, 3), round(b, 3)] for a, b in zip(lon[::2], lat[::2])] + [[round(lon[-1], 3), round(lat[-1], 3)]]))
    weak = [[[round(a, 3), round(b, 3)] for a, b in zip(p[::2, 0] / K.KX + 140, p[::2, 1] / K.KY + 36)] + [[round(p[-1, 0] / K.KX + 140, 3), round(p[-1, 1] / K.KY + 36, 3)]]
            for p in (r['xy'] for r in K.front_runs(G, TFP, nx, ny, V, THRW, 20))]
    iso = []
    for r in K.front_runs(G, TFP, nx, ny, V, THR, L_OK, U=U):
        if not K.wind_ok(r) or is_boso(r['xy']): continue
        q_ = extend(F, G, r)
        if q_ is not None and len(q_) >= 2:
            iso.append([[round(a, 3), round(b, 3)] for a, b in zip(q_[::2, 0] / K.KX + 140, q_[::2, 1] / K.KY + 36)]
                       + [[round(q_[-1, 0] / K.KX + 140, 3), round(q_[-1, 1] / K.KY + 36, 3)]])
    g = F[mask]
    q = lambda a, s=10: [None if not np.isfinite(v) else int(round(v * s)) for v in a]
    return dict(t=t.strftime('%Y-%m-%d %H:%M'), g=q(g), T=q(T), ws=q(ws), wd=[None if not np.isfinite(v) else int(v) for v in wd], lines=lines, weak=weak, iso=iso, ws_=wind_contours(np.where(mask, V, np.nan)), we_=wind_contours(np.where(mask, -U, np.nan)))


def init(a, b, c, w):
    global A, names, xy, mask, THR, THRW
    A = pickle.load(open(a, 'rb')); S = load_stations(b); names = [n for n in S if n in A]
    xy = K.station_xy(S, names); mask = K.make_mask(xy); THR = c; THRW = w


if __name__ == '__main__':
    PK, SC, D, O, CACHE = sys.argv[1:6]; os.makedirs(O, exist_ok=True)
    THR0 = float(np.load(f'{D}/nm_runs.npz')['thrs'][1]); THRW0 = float(np.load(f'{D}/nm_runs.npz')['thrs'][0])
    init(PK, SC, THR0, THRW0)
    S = load_stations(SC)
    # 背景の地図
    x0, y1 = tile_xy(LON0, LAT0); x1, y0 = tile_xy(LON1, LAT1); tx0, tx1, ty0, ty1 = int(x0), int(x1), int(y0), int(y1)
    img = Image.new('RGB', ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256))
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1): img.paste(get_tile(Z, tx, ty, CACHE), ((tx - tx0) * 256, (ty - ty0) * 256))
    img.save(f'{O}/map.jpg', quality=85, optimize=True)
    gy, gx = np.where(mask)
    meta = dict(zoom=Z, tx0=tx0, ty0=ty0, w=img.width, h=img.height, thr=round(THR0, 1), thrw=round(THRW0, 1),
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
    with Pool(4, initializer=init, initargs=(PK, SC, THR0, THRW0)) as pool:
        fr = dict(zip(allh, pool.map(frame, allh, chunksize=8)))
    WP = load_wp(D, allh)
    FP = pd.read_csv(f'{D}/fujibe_passages.csv', parse_dates=['t']) if os.path.exists(f'{D}/fujibe_passages.csv') else None
    idx = {n: i for i, n in enumerate(meta['st'] and [x['n'] for x in meta['st']])}
    nwp = 0
    for e, hrs, v3 in jobs:
        frames = []
        for t in hrs:
            f = dict(fr[t]); f['in'] = int(SP.start[e] <= t <= SP.end[e]); f['v'] = v3.get(f['t'])
            if FP is not None:
                x = FP[FP.t == t]; f['fp'] = [[idx[n], int(sg)] for n, sg in zip(x.station, x.sign) if n in idx]
            frames.append(f)
        prof = None
        if WP is not None:
            prof = {}
            for code, jp in WPST:
                U, V = [], []
                for t in hrs:
                    u_, v_ = [], []
                    for h in WPH:
                        try: r = WP.loc[(code, h, t)]; u_.append(int(round(r.u * 10))); v_.append(int(round(r.v * 10)))
                        except KeyError: u_.append(None); v_.append(None)
                    U.append(u_); V.append(v_)
                if any(x is not None for row in U for x in row): prof[jp] = dict(k=idx[jp], u=U, v=V)
            prof = prof or None
            nwp += prof is not None
        json.dump(clean(dict(id=int(e), frames=frames, prof=prof, ph=WPH)), open(f'{O}/ev_{e}.json', 'w'), separators=(',', ':'), allow_nan=False)
        meta['events'][[x['id'] for x in meta['events']].index(int(e))]['wp'] = int(prof is not None)
    print('ウィンドプロファイラのある事例', nwp)
    json.dump(meta, open(f'{O}/events.json', 'w'), ensure_ascii=False, separators=(',', ':'))
    print('事例', len(jobs), '時刻', len(allh), '地図', img.size)
