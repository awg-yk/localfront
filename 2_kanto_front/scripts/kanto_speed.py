"""明瞭な前線(11〜3月の上位5%の温度傾度・50 km以上・風の差2 m/s以上・6時間以上続く。風の差は南風成分か東風成分、2026-12-21 から)の位置と移動速度を求め、
動いた前線と止まった前線で、Yoshikado (1998) が挙げた停滞の条件にあたる量を比べる。

【事例】 kanto_nm_run.py の候補ラインから、上位5%(21.6 ℃/100 km)・長さ50 km以上・風の差(南風成分か東風成分)2 m/s以上のラインがある時刻が
        6時間以上続く区間(1時間の途切れは可)。16冬(2009/10〜2024/25)の11〜3月。
【位置】 事例の各時刻に格子法を計算し直し、条件を満たす前線ライン(黒線)を、kanto_extend.py の方法で延ばした線
        (黒線の気温の等温線を、温度傾度が冬の中央値6.8 ℃/100 km を下回るところか、データのある範囲の端までたどった線)を
        前線の位置とし、2 kmおきの点にする(黒線だけより長く、しきい値の前後での伸び縮みに左右されにくい)。
        延ばした線が見つからない黒線は、黒線のまま使う。
        前線の両側の気温差・南風成分・温度傾度は、これまでどおり黒線の上で測る(前線の最もはっきりした部分の性質)。
【速度】 隣り合う2時刻の前線ラインで、後の時刻の各点から前の時刻のラインの最も近い点を探し(40 km以内)、
        その点での「冷たい側へ向かう向き」の成分を、その1時間の移動距離とする(前線に直角な速度)。
        正 = 前線が冷たい側へ進んだ(暖かい空気が押し込んだ)、負 = 暖かい側へ戻った(冷たい空気が押し出した)。
        点の中央値をその1時間の速度とし、対応する点が10点(20 km)未満の時刻は使わない。
        南北の速度(岡 2026 と同じ見方)= 前線ラインの平均緯度(長さで重み付け)の1時間の変化。北向きが正。
【事例の速度・停滞と移動の分け方・停滞の条件の比較】 kanto_speed_summary.py で行う(このスクリプトは1時間ごとの値を出すだけ)。
【停滞の条件にあたる量】(Yoshikado 1998 の4条件のうち、時別値で測れるもの)
  - 前線の両側の気温差: 前線ラインから暖かい側・冷たい側へ15 kmの点の気温差(事例の平均)。冷たい空気の強さ
  - 内陸の冷え込み: 北緯36°以北の地点の平均気温の、事例開始の6時間前から開始までの変化(条件1: 前夜の放射冷却)
  - 暖かい南風の強さ: 大島の地上の南風成分(事例の平均。岡 2026 と同じ地点)、暖かい側の南風成分(格子、15 km)
    勝浦のウィンドプロファイラの1000 m以下の平均の南北成分(2020年以降の事例だけ)(条件3)
  - 冷たい空気の層の厚さ: 熊谷のウィンドプロファイラで、地上が北寄り(-1 m/s以下)の時刻に、南風(+1 m/s以上)が最初に
    現れる高さ(2020年以降の事例だけ)。一番低い高さ(約300 m)で既に南風なら「300 m未満」
  - 朝の日射(条件2)と寒冷前線の接近(条件4)は、時別値に日照時間・気圧がないため扱えない。
出力: <data>/speed_hourly_all.csv(事例×時刻の速度と各量)、<data>/speed_spans_all.csv(事例の開始・終了)
使い方: python3 kanto_speed.py <hourly.pkl> <stations.csv> <data> <figures>   (<figures> は使わないが、引数の並びをそろえるため残す)
"""
import sys, pickle, glob
import numpy as np, pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree
from scipy import stats
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import kanto_grid as K
from kanto_grid_cells import event_spans
from kanto_common import load_stations
from kanto_extend import extend

import os
# 温度傾度のしきい値: 0 = 上位10%、1 = 上位5%(既定、2026-12-21 から。以前は 2 = 上位3%、145事例)。環境変数 SPEED_K で変えられる
K_THR, L_MIN, DV_MIN, DUR = int(os.environ.get('SPEED_K', 1)), 50, 2, 6
DMAX, NMIN, STEP = 40.0, 10, 2.0


def resample(p):
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; q = np.arange(0, s[-1] + 1e-9, STEP)
    return np.c_[np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])]


def hour_state(t):
    """その時刻の前線ラインの点(2 kmおき)、点での暖かい側への単位ベクトル、気温差・暖かい側と冷たい側の南風成分。"""
    T = np.array([A[n].temp.get(t, np.nan) for n in names]); ws = np.array([A[n].ws.get(t, np.nan) for n in names])
    wd = np.array([A[n].wd.get(t, np.nan) for n in names]); Vs = -ws * np.cos(np.radians(wd)); Vs[ws == 0] = 0.0
    Us = -ws * np.sin(np.radians(wd)); Us[ws == 0] = 0.0
    F = K.interp(xy, T, mask); G, TFP, nx, ny = K.gradients(F); V = K.interp(xy, Vs, mask); U = K.interp(xy, Us, mask)
    runs = [r for r in K.front_runs(G, TFP, nx, ny, V, THR, L_MIN, U=U) if K.wind_ok(r)]
    if not runs: return None
    ax = (K.GY[:, 0], K.GX[0])
    I = {k: RegularGridInterpolator(ax, np.nan_to_num(a, nan=np.nan), bounds_error=False, fill_value=np.nan)
         for k, a in (('nx', nx), ('ny', ny), ('T', F), ('V', V))}
    Pc = np.concatenate([resample(r['xy']) for r in runs])                     # 黒線(性質を測る)
    nc = np.c_[I['nx'](Pc[:, ::-1]), I['ny'](Pc[:, ::-1])]
    w, c = Pc + 15 * nc, Pc - 15 * nc
    ext = []
    for r in runs:
        q = extend(F, G, r); ext.append(q if q is not None and len(q) >= 2 else r['xy'])
    P = np.concatenate([resample(q) for q in ext])                              # 延ばした線(位置と速度)
    n = np.c_[I['nx'](P[:, ::-1]), I['ny'](P[:, ::-1])]
    L = np.array([np.sum(np.hypot(*np.diff(q, axis=0).T)) for q in ext]); la = np.array([q[:, 1].mean() / K.KY + 36 for q in ext])
    return dict(P=P, n=n, dT=np.nanmean(I['T'](w[:, ::-1]) - I['T'](c[:, ::-1])), Vw=np.nanmean(I['V'](w[:, ::-1])),
                Vc=np.nanmean(I['V'](c[:, ::-1])), lat=np.average(la, weights=L), len=L.sum(), len_core=float(sum(r['len_km'] for r in runs)), G=np.average([r['G_mean'] for r in runs], weights=L))


def step_speed(a, b):
    """時刻a→b(1時間)の前線に直角な移動(km/h)。冷たい側へ進むと正。"""
    ok = np.isfinite(a['n']).all(1)
    if ok.sum() < NMIN: return np.nan, 0
    tree = cKDTree(a['P'][ok]); d, j = tree.query(b['P'], distance_upper_bound=DMAX)
    m = np.isfinite(d)
    if m.sum() < NMIN: return np.nan, int(m.sum())
    disp = b['P'][m] - a['P'][ok][j[m]]; nn = a['n'][ok][j[m]]
    return float(np.median(-(disp * nn).sum(1))), int(m.sum())


def profiler_hourly(files):
    out = []
    for f in files:
        w = pd.read_csv(f, parse_dates=['time'], usecols=['time', 'station', 'height_m', 'v', 'qc'])
        w = w[(w.qc == 128) & w.v.notna() & (w.height_m <= 2000) & w.station.isin(['kumagaya', 'katsuura'])]
        w['hour'] = w.time.dt.ceil('h'); w = w[(w.hour - w.time) <= pd.Timedelta('20min')]
        out.append(w.groupby(['hour', 'station', 'height_m']).v.mean())
    s = pd.concat(out); return s[~s.index.duplicated()].sort_index()


if __name__ == '__main__':
    A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); D, Fg = sys.argv[3], sys.argv[4]
    names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
    R = np.load(f'{D}/nm_runs.npz'); THR = float(R['thrs'][K_THR])
    runs = pd.DataFrame({k: R[k] for k in ('t', 'k', 'len', 'dv', 'de')}); runs['t'] = pd.to_datetime(runs.t)
    r = runs[(runs.k == K_THR) & (runs.len >= L_MIN) & ((runs.dv >= DV_MIN) | (runs.de >= DV_MIN))]
    IDX = pd.date_range('2009-11-01 01:00', '2025-04-01 00:00', freq='h')
    front = pd.Series(IDX.isin(r.t.unique()) & IDX.month.isin([11, 12, 1, 2, 3]), index=IDX)
    spans = event_spans(front, DUR, 1)
    print('事例', len(spans), ' しきい値', THR, flush=True)

    inland = [n for n in names if S[n][0] >= 36.0]
    Tin = pd.DataFrame({n: A[n].temp for n in inland}).mean(1)
    osh = A['大島']; Vosh = -osh.ws * np.cos(np.radians(osh.wd)); Vosh[osh.ws == 0] = 0.0
    WP = profiler_hourly(sorted(glob.glob(f'{D}/windprofiler/wp_20[2][0-9].csv.gz')))

    def katsuura_v(t):
        try: x = WP.loc[(t, 'katsuura')]; x = x[x.index <= 1000]; return x.mean() if len(x) else np.nan
        except KeyError: return np.nan

    def kumagaya_depth(t):
        a = A['熊谷']; v0 = -a.ws.get(t, np.nan) * np.cos(np.radians(a.wd.get(t, np.nan))) if a.ws.get(t, 0) > 0 else 0.0
        if not (v0 <= -1): return np.nan
        try: x = WP.loc[(t, 'kumagaya')]
        except KeyError: return np.nan
        if len(x) < 2: return np.nan
        s = x[x >= 1]
        return float(s.index[0]) if len(s) else np.nan

    H = []
    for e, (a, b) in enumerate(spans):
        hrs = pd.date_range(a, b, freq='h'); st = {t: hour_state(t) for t in hrs}
        for t0, t1 in zip(hrs[:-1], hrs[1:]):
            s0, s1 = st[t0], st[t1]
            v, nm = step_speed(s0, s1) if (s0 and s1) else (np.nan, 0)
            ns = (s1['lat'] - s0['lat']) * K.KY if (s0 and s1) else np.nan
            H.append(dict(event=e, t=t1, speed=v, n_match=nm, ns_speed=ns))
        for t in hrs:
            s = st[t]
            if s: H.append(dict(event=e, t=t, lat=s['lat'], dT=s['dT'], Vw=s['Vw'], Vc=s['Vc'], G=s['G'], len=s['len'], len_core=s['len_core'],
                                 Voshima=Vosh.get(t, np.nan), v_katsuura=katsuura_v(t), depth_kumagaya=kumagaya_depth(t), state=True))
        print(f'{e + 1}/{len(spans)}', flush=True)
    Hd = pd.DataFrame(H)
    Hd.to_csv(f'{D}/speed_hourly_all.csv', index=False)
    pd.DataFrame([dict(event=e, start=a, end=b) for e, (a, b) in enumerate(spans)]).to_csv(f'{D}/speed_spans_all.csv', index=False)
    print('保存: speed_hourly_all.csv, speed_spans_all.csv(次は kanto_event_select.py → kanto_speed_summary.py)')
