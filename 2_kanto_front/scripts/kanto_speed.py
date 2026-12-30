"""局地前線の事例(kanto_event_select.py の局地前線の事例。条件は kanto_profile_events.py)の位置と移動速度を求め、
動いた前線と止まった前線で、Yoshikado (1998) が挙げた停滞の条件にあたる量を比べる。

【事例】 speed_spans.csv。線は、風の境目が20 km以内に50 km以上並ぶ等温線のうち、温度傾度の合計(平均 × 長さ)が一番大きいもの(1時刻に1本)で、5 ℃以上の組と少なくとも1つ交わるもの(kanto_strong_lines.py。2026-12-28 から)(kanto_front_line.py)で、事例の型(南・東)の線。
【位置】 事例の各時刻に格子法を計算し直し、条件を満たす前線ライン(黒線)を、同じ線の続きに沿って延ばした線(2026-12-28 からは延ばさないので、黒線そのもの)
        (温度傾度が冬の中央値6.8 ℃/100 km を下回るところか、データのある範囲の端までたどった線)を
        前線の位置とし、2 kmおきの点にする(黒線だけより長く、しきい値の前後での伸び縮みに左右されにくい)。
        前線の両側の気温差・南風成分・温度傾度は、これまでどおり黒線の上で測る(前線の最もはっきりした部分の性質)。
【速度】 隣り合う2時刻の前線ラインで、後の時刻の各点から前の時刻のラインの最も近い点を探し(40 km以内)、
        その点での「冷たい側へ向かう向き」(前線ラインに直角で、風の弱い側)の成分を、その1時間の移動距離とする(前線に直角な速度)。
        正 = 前線が冷たい側へ進んだ(暖かい空気が押し込んだ)、負 = 暖かい側へ戻った(冷たい空気が押し出した)。
        点の中央値をその1時間の速度とし、対応する点が10点(20 km)未満の時刻は使わない。
        南北の速度(岡 2026 と同じ見方)= 前線ラインの平均緯度(長さで重み付け)の1時間の変化。北向きが正。
【事例の速度・停滞と移動の分け方・停滞の条件の比較】 kanto_speed_summary.py で行う(このスクリプトは1時間ごとの値を出すだけ)。
【停滞の条件にあたる量】(Yoshikado 1998 の4条件のうち、時別値で測れるもの)
  - 前線の両側の気温差: 前線ラインから暖かい側・冷たい側へ15 kmの点の気温差(事例の平均)。冷たい空気の強さ
  - 内陸の冷え込み: 北緯36°以北の地点の平均気温の、事例開始の6時間前から開始までの変化(条件1: 前夜の放射冷却)
  - 暖かい南風の強さ: 大島の地上の南風成分(事例の平均。岡 2026 と同じ地点)、暖かい側の南風成分(格子、15 km)
    勝浦のウィンドプロファイラの1000 m以下の平均の南北成分(条件3)
  - 冷たい空気の層の厚さ: 熊谷のウィンドプロファイラで、地上が北寄り(-1 m/s以下)の時刻に、南風(+1 m/s以上)が最初に
    現れる高さ。一番低い高さ(約300 m)で既に南風なら「300 m未満」
  - 朝の日射(条件2)と寒冷前線の接近(条件4)は、時別値に日照時間・気圧がないため扱えない。
出力: <data>/speed_hourly.csv(事例×時刻の速度と各量)
使い方: python3 kanto_speed.py <hourly.pkl> <stations.csv> <data> <figures>   (<figures> は使わないが、引数の並びをそろえるため残す)
"""
import sys, pickle, glob
from multiprocessing import get_context
import numpy as np, pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree
from scipy import stats
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import kanto_grid as K, kanto_front_line as FL
from kanto_grid_cells import event_spans
from kanto_common import load_stations

from kanto_strong_lines import strong
from kanto_profile_runs import threshold     # 0 = 温度傾度のしきい値は使わない
L_MIN = 50
DMAX, NMIN, STEP = 40.0, 10, 2.0


def resample(p):
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; q = np.arange(0, s[-1] + 1e-9, STEP)
    return np.c_[np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])]


def hour_state(t, types='南東'):
    """その時刻の前線ラインの点(2 kmおき)、点での暖かい側への単位ベクトル、気温差・暖かい側と冷たい側の南風成分。"""
    T = np.array([A[n].temp.get(t, np.nan) for n in names]); ws = np.array([A[n].ws.get(t, np.nan) for n in names])
    wd = np.array([A[n].wd.get(t, np.nan) for n in names]); Vs = -ws * np.cos(np.radians(wd)); Vs[ws == 0] = 0.0
    Us = -ws * np.sin(np.radians(wd)); Us[ws == 0] = 0.0
    F = K.interp(xy, T, mask); G, TFP, nx, ny = K.gradients(F); V = K.interp(xy, Vs, mask); U = K.interp(xy, Us, mask)
    pk = PICK.get(t); runs = strong(FL.lines(F, V, U, THR, L_MIN, types, pick=pk), xy, T) if pk else []     # 前後の線とつながるように選んだ線(kanto_profile_runs.py。ビューアに描く線と同じ)
    if not runs: return None
    ax = (K.GY[:, 0], K.GX[0])
    I = {k: RegularGridInterpolator(ax, np.nan_to_num(a, nan=np.nan), bounds_error=False, fill_value=np.nan)
         for k, a in (('nx', nx), ('ny', ny), ('T', F), ('V', V))}
    Pc = np.concatenate([resample(r['xy']) for r in runs])                     # 黒線(性質を測る)
    nc = np.c_[I['nx'](Pc[:, ::-1]), I['ny'](Pc[:, ::-1])]
    w, c = Pc + 15 * nc, Pc - 15 * nc
    el = FL.ext_lines(runs); ext = [q for _, q, _ in el]
    P = np.concatenate([resample(q) for q in ext])                              # 延ばした線(位置と速度)
    n = np.concatenate([w_[cKDTree(q).query(resample(q))[1]] for _, q, w_ in el])   # 線に直角で、風の強い側(暖かい側)を向く
    L = np.array([np.sum(np.hypot(*np.diff(q, axis=0).T)) for q in ext]); la = np.array([q[:, 1].mean() / K.KY + 36 for q in ext])
    return dict(P=P, n=n, dT=np.nanmean(I['T'](w[:, ::-1]) - I['T'](c[:, ::-1])), Vw=np.nanmean(I['V'](w[:, ::-1])),
                Vc=np.nanmean(I['V'](c[:, ::-1])), lat=np.average(la, weights=L), len=L.sum(), len_core=float(sum(r['len'] for r in runs)), G=np.average([r['G'] for r in runs], weights=[r['len'] for r in runs]))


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
    names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy); THR = threshold(D); PICK = FL.picks(D)
    E_ = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end']); spans = list(zip(E_.event, E_.start, E_.end)); TY = dict(zip(E_.event, E_.ty)); print('事例', len(spans), ' しきい値', THR, flush=True)

    inland = [n for n in names if S[n][0] >= 36.0]
    Tin = pd.DataFrame({n: A[n].temp for n in inland}).mean(1)
    osh = A['大島']; Vosh = -osh.ws * np.cos(np.radians(osh.wd)); Vosh[osh.ws == 0] = 0.0
    WP = profiler_hourly(sorted(glob.glob(f'{D}/windprofiler/wp_20*.csv.gz')))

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

    def one(k):
        e, a, b = spans[k]; H = []; hrs = pd.date_range(a, b, freq='h'); st = {t: hour_state(t, TY[e]) for t in hrs}
        for t0, t1 in zip(hrs[:-1], hrs[1:]):
            s0, s1 = st[t0], st[t1]
            v, nm = step_speed(s0, s1) if (s0 and s1) else (np.nan, 0)
            ns = (s1['lat'] - s0['lat']) * K.KY if (s0 and s1) else np.nan
            H.append(dict(event=e, t=t1, speed=v, n_match=nm, ns_speed=ns))
        for t in hrs:
            s = st[t]
            if s: H.append(dict(event=e, t=t, lat=s['lat'], dT=s['dT'], Vw=s['Vw'], Vc=s['Vc'], G=s['G'], len=s['len'], len_core=s['len_core'],
                                 Voshima=Vosh.get(t, np.nan), v_katsuura=katsuura_v(t), depth_kumagaya=kumagaya_depth(t), state=True))
        return H

    with get_context('fork').Pool(4) as p: Hd = pd.DataFrame([h for x in p.imap(one, range(len(spans)), chunksize=4) for h in x])
    Hd.to_csv(f'{D}/speed_hourly.csv', index=False); print('保存: speed_hourly.csv(次は kanto_speed_summary.py)')
