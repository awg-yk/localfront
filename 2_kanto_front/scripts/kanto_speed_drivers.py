"""前線を動かす(止める)ものは何か: 前線の両側の風の「前線に直角な成分」と、前線の移動を点ごとに比べる(180事例、時別値)。

kanto_speed_map.py と同じ点ごとの移動(3時間)に加えて、前の時刻(t−3)の線の各点で次を測る(前後の時刻の平均)。
  - 暖かい側の押し: 前線から暖かい側へ15 kmの点の風の、冷たい側へ向かう成分(m/s)。正 = 暖かい空気が前線へ吹き込む
  - 冷たい側の押し: 前線から冷たい側へ15 kmの点の風の、暖かい側へ向かう成分(m/s)。正 = 冷たい空気が前線へ吹き出す
  - 押しの差 = 暖かい側の押し − 冷たい側の押し(正なら暖かい空気のほうが強く押している)
  - 両側の気温差(℃、15 kmの点どうし)、前線の向き(暖かい側が向く方位)、時刻
地域ごと・事例×時刻ごとに点の中央値をとって比べる。
出力: <data>/speed_drivers_hourly.csv、<data>/speed_drivers_summary.md、<figures>/speed_drivers.png
使い方: python3 kanto_speed_drivers.py <hourly.pkl> <stations.csv> <data> <figures>
"""
import sys, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import kanto_grid as K
import kanto_speed as KS
from kanto_common import load_stations

W, DMAX, OFF = 3, 60.0, 15.0
REG = [('茨城の内陸', lambda la, lo: la >= 36.0),
       ('埼玉・東京の北部', lambda la, lo: (la >= 35.75) & (la < 36.0) & (lo < 140.0)),
       ('東京湾の北岸〜千葉県北西部', lambda la, lo: (la >= 35.55) & (la < 35.75) & (lo >= 139.75) & (lo < 140.2)),
       ('東京・神奈川', lambda la, lo: (la >= 35.3) & (la < 35.75) & (lo < 139.75)),
       ('千葉県東部・九十九里', lambda la, lo: (la >= 35.3) & (la < 35.9) & (lo >= 140.2)),
       ('房総半島の南部', lambda la, lo: la < 35.3)]


def init(hp, sp, dp):
    KS.A = pickle.load(open(hp, 'rb')); S = load_stations(sp)
    KS.names = [n for n in S if n in KS.A]; KS.xy = K.station_xy(S, KS.names); KS.mask = K.make_mask(KS.xy)
    KS.THR = float(np.load(f'{dp}/nm_runs.npz')['thrs'][KS.K_THR])


def wind_grids(t):
    """その時刻の風の東西・南北成分の格子(補間)と気温の格子の補間関数"""
    ws = np.array([KS.A[n].ws.get(t, np.nan) for n in KS.names]); wd = np.array([KS.A[n].wd.get(t, np.nan) for n in KS.names])
    T = np.array([KS.A[n].temp.get(t, np.nan) for n in KS.names])
    u = -ws * np.sin(np.radians(wd)); v = -ws * np.cos(np.radians(wd)); u[ws == 0] = 0; v[ws == 0] = 0
    ax = (K.GY[:, 0], K.GX[0])
    return [RegularGridInterpolator(ax, K.interp(KS.xy, a, KS.mask), bounds_error=False, fill_value=np.nan) for a in (u, v, T)]


def one(arg):
    e, a, b = arg
    hrs = pd.date_range(a, b, freq='h'); st = {t: KS.hour_state(t) for t in hrs}; wg = {t: wind_grids(t) for t in hrs}
    out = []
    for t0, t1 in zip(hrs[:-W], hrs[W:]):
        s0, s1 = st[t0], st[t1]
        if not (s0 and s1): continue
        ok = np.isfinite(s0['n']).all(1)
        if ok.sum() < KS.NMIN: continue
        d, j = cKDTree(s0['P'][ok]).query(s1['P'], distance_upper_bound=DMAX); m = np.isfinite(d)
        if m.sum() < KS.NMIN: continue
        pa, pb, nn = s0['P'][ok][j[m]], s1['P'][m], s0['n'][ok][j[m]]
        v = -((pb - pa) * nn).sum(1) / W
        w, c = pa + OFF * nn, pa - OFF * nn
        vals = {}
        for tag, q in (('w', w), ('c', c)):
            uu = np.nanmean([wg[t][0](q[:, ::-1]) for t in (t0, t1)], 0); vv = np.nanmean([wg[t][1](q[:, ::-1]) for t in (t0, t1)], 0)
            TT = np.nanmean([wg[t][2](q[:, ::-1]) for t in (t0, t1)], 0)
            vals[tag] = (uu * nn[:, 0] + vv * nn[:, 1], TT)            # 暖かい側へ向かう成分
        lon = pa[:, 0] / K.KX + 140; lat = pa[:, 1] / K.KY + 36
        az = np.degrees(np.arctan2(nn[:, 0], nn[:, 1])) % 360
        for name, f in REG:
            r = f(lat, lon)
            if r.sum() < 3: continue
            pw, pc = -vals['w'][0][r], vals['c'][0][r]
            out.append(dict(event=e, t=t1, region=name, n=int(r.sum()), v=np.median(v[r]),
                            push_w=np.nanmedian(pw), push_c=np.nanmedian(pc), push=np.nanmedian(pw - pc),
                            dT=np.nanmedian(vals['w'][1][r] - vals['c'][1][r]),
                            az=float(np.degrees(np.arctan2(np.sin(np.radians(az[r])).mean(), np.cos(np.radians(az[r])).mean())) % 360)))
    return out


if __name__ == '__main__':
    HP, SP, D, Fg = sys.argv[1:5]
    sp = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end'])
    with Pool(None, initializer=init, initargs=(HP, SP, D)) as p:
        res = p.map(one, [(int(r.event), r.start, r.end) for r in sp.itertuples()])
    H = pd.DataFrame([x for r in res for x in r]); H['hour'] = (H.t - pd.Timedelta(hours=W / 2)).dt.hour
    H.round(3).to_csv(f'{D}/speed_drivers_hourly.csv', index=False)
    print(len(H))
