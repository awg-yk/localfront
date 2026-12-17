"""事例ビューアに「岡(2026)の方法の事例」(kanto_oka_method.py の oka_events.csv、16冬・11〜3月の419事例。okp = 岡と同じ期間・月)を入れるためのデータを作る。

事例の3時間前から3時間後までの1時間ごとに、格子法の事例と同じ中身(make_viewer_data.frame: 格子の気温、59地点の気温・風、
格子法の前線ライン、海岸まで延ばした線)に加えて、次を入れる。
  - oka:  岡の方法で選んだ線(南風成分 +1 m/s の等値線のうち、長さ20 km以上で、線の上の平均の温度傾度が最大の1本)。
          kanto_oka_method.one と同じ計算(気温は6.5 ℃/km で海面の高さに直す)。③④を満たさない時刻でも、線だけは描けるように計算する。
  - oko:  選ばれなかった +1 m/s の等値線(20 km以上)。ビューアで細い点線にする。
  - dT:   ΔT = 館山 − 熊谷(どちらも海面の高さに直した気温)
  - tw:   館山の風向・風速
  - c3, c4: 条件③(ΔT >= 3 ℃)、④(館山が東〜南〜西の風で5 m/s以上)を満たすか
  - gr:   格子法の前線ライン(ビューアの黒線: 上位3%・50 km以上・風の差2 m/s以上)があるか。事例の一覧の grid は、事例の期間のうち gr がある時刻の割合(%)
  - ov:   岡の方法の速さ(平均緯度の1時間の変化、北向きが正、km/h)。oka_speed.csv の値(⑥を満たす時刻だけ)
  - ウィンドプロファイラ(熊谷・水戸・勝浦)の高さ別の風(make_viewer_data と同じ)
出力: <viewer>/oka/events.json と b_<番号÷10>.json(10事例ずつ)。背景の地図は viewer の map.jpg / map_relief.jpg をそのまま使う。
使い方: python3 make_viewer_oka.py <hourly.pkl> <stations.csv> <data> <viewer>
"""
import sys, os, json
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.interpolate import RegularGridInterpolator
import kanto_grid as K
import make_viewer_data as MV
import kanto_oka_method as KO
from kanto_extend import _contour

PAD = 3
import os as _os
RULE = _os.environ.get("OKA_RULE", "lenG")   # 線の選び方: G = 平均の温度傾度が最大、lenG = 温度傾度を線に沿って足した値(長さ×平均)が最大


def clean(x):
    """JSON に NaN を書かない(ブラウザが読めない)。NaN は null にする。"""
    if isinstance(x, float) and not np.isfinite(x): return None
    if isinstance(x, dict): return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list): return [clean(v) for v in x]
    return x
ll = lambda s: [[round(x / K.KX + 140, 3), round(y / K.KY + 36, 3)] for x, y in s[::2]] + [[round(s[-1, 0] / K.KX + 140, 3), round(s[-1, 1] / K.KY + 36, 3)]]


def init(hp, sp, thr, thrw):
    MV.init(hp, sp, thr, thrw)
    KO.A, KO.S = MV.A, KO.load_stations(sp); KO.names, KO.xy, KO.mask = MV.names, MV.xy, MV.mask
    KO.alt = np.array([KO.S[n][2] for n in KO.names])


def oka_lines(t):
    """kanto_oka_method.one と同じ計算で、+1 m/s の等値線(20 km以上)をすべて返し、選ばれる1本の番号も返す。"""
    T = np.array([KO.A[n].temp.get(t, np.nan) for n in KO.names]) + KO.LAPSE * KO.alt / 1000
    ws = np.array([KO.A[n].ws.get(t, np.nan) for n in KO.names]); wd = np.array([KO.A[n].wd.get(t, np.nan) for n in KO.names])
    V = -ws * np.cos(np.radians(wd)); V[ws == 0] = 0.0
    F = K.interp(KO.xy, T, KO.mask); G = K.gradients(F)[0]; Vg = K.interp(KO.xy, V, KO.mask)
    if np.isnan(Vg).all(): return [], None
    GI = RegularGridInterpolator((K.GY[:, 0], K.GX[0]), G, bounds_error=False, fill_value=np.nan)
    L = []
    for s in _contour(np.where(np.isfinite(Vg), Vg, np.nan), 1.0):
        if np.hypot(*np.diff(s, axis=0).T).sum() < KO.LMIN: continue
        g = float(np.nanmean(GI(s[:, ::-1])))
        if np.isfinite(g): L.append((g, s))
    if not L: return [], None
    gs = [g * np.hypot(*np.diff(s, axis=0).T).sum() if RULE == "lenG" else g for g, s in L]; b = int(np.argmax(gs)); return L, b


def frame(t):
    f = MV.frame(t)
    L, b = oka_lines(t)
    f['oka'] = None if b is None else dict(p=ll(L[b][1]), G=(round(L[b][0]) if np.isfinite(L[b][0]) else None), len=round(float(np.hypot(*np.diff(L[b][1], axis=0).T).sum())))
    f['oko'] = [ll(s) for i, (_, s) in enumerate(L) if i != b]
    return f


if __name__ == '__main__':
    PK, SC, D, VW = sys.argv[1:5]; O = f'{VW}/oka'; os.makedirs(O, exist_ok=True)
    thr = np.load(f'{D}/nm_runs.npz')['thrs']; THR0, THRW0 = float(thr[2]), float(thr[0])
    init(PK, SC, THR0, THRW0)
    meta = json.load(open(f'{VW}/events.json')); meta.pop('events')
    EV = pd.read_csv(f'{D}/oka_events.csv', parse_dates=['start', 'end'])
    SPD = pd.read_csv(f'{D}/oka_speed.csv', parse_dates=['t'])
    HO = pd.read_csv(f'{D}/oka_hourly.csv', parse_dates=['t'])
    A, S = MV.A, KO.S
    corr = lambda n, t: A[n].temp.get(t, np.nan) + KO.LAPSE * S[n][2] / 1000
    events, jobs = [], []
    for r in EV.itertuples():
        hrs = pd.date_range(r.start - pd.Timedelta(f'{PAD}h'), r.end + pd.Timedelta(f'{PAD}h'), freq='h')
        x = HO[(HO.t >= r.start) & (HO.t <= r.end)]
        sp = SPD[SPD.event == r.event]
        events.append(dict(id=int(r.event), start=r.start.strftime('%Y-%m-%d %H:%M'), end=r.end.strftime('%Y-%m-%d %H:%M'), dur=int(r.dur),
                           dT=round(float(x.dT.mean()), 1), lat=round(float(x.lat.mean()), 2),
                           net=round(float(sp.v.sum()), 1) if len(sp) else None, okp=int(r.oka_period)))
        jobs.append((int(r.event), hrs, r.start, r.end, {t: float(v) for t, v in zip(sp.t, sp.v)}))
    allh = sorted({t for j in jobs for t in j[1]})
    print('事例', len(jobs), '時刻', len(allh), flush=True)
    with Pool(4, initializer=init, initargs=(PK, SC, THR0, THRW0)) as pool:
        fr = dict(zip(allh, pool.map(frame, allh, chunksize=8)))
    WP = MV.load_wp(D, allh); idx = {n: i for i, n in enumerate(x['n'] for x in meta['st'])}
    nwp = 0; BUN = {}
    for (e, hrs, a, b, ov), ev in zip(jobs, events):
        frames = []
        for t in hrs:
            f = dict(fr[t]); f['in'] = int(a <= t <= b)
            dT = corr('館山', t) - corr('熊谷', t); tw = A['館山'].loc[t] if t in A['館山'].index else None
            f['dT'] = None if not np.isfinite(dT) else round(float(dT), 1)
            f['tw'] = None if tw is None or not np.isfinite(tw.ws) else [None if not np.isfinite(tw.wd) else int(tw.wd), round(float(tw.ws), 1)]
            f['c3'] = int(f['dT'] is not None and f['dT'] >= KO.DT_MIN)
            f['c4'] = int(tw is not None and np.isfinite(tw.ws) and tw.ws >= KO.WS_MIN and 90 <= tw.wd <= 270)
            f['ov'] = round(ov[t], 1) if t in ov else None
            f['gr'] = int(any(l['ok'] for l in f['lines']))   # ビューアの黒線(上位3%・50 km以上・風の差2 m/s以上)がある
            frames.append(f)
        prof = None
        if WP is not None:
            prof = {}
            for code, jp in MV.WPST:
                U, V = [], []
                for t in hrs:
                    u_, v_ = [], []
                    for h in MV.WPH:
                        try: r_ = WP.loc[(code, h, t)]; u_.append(int(round(r_.u * 10))); v_.append(int(round(r_.v * 10)))
                        except KeyError: u_.append(None); v_.append(None)
                    U.append(u_); V.append(v_)
                if any(x is not None for row in U for x in row): prof[jp] = dict(k=idx[jp], u=U, v=V)
            prof = prof or None
        nwp += prof is not None; ev['wp'] = int(prof is not None)
        ins_ = [f for f in frames if f['in']]; ev['grid'] = round(sum(f['gr'] for f in ins_) / len(ins_) * 100)
        BUN.setdefault(e // 10, {})[str(e)] = dict(id=e, frames=frames, prof=prof, ph=MV.WPH)
    # アーティファクトのファイル数の上限(512)があるので、10事例ずつ1つのファイル b_<番号÷10>.json にまとめる
    for b, d in BUN.items(): json.dump(clean(d), open(f'{O}/b_{b}.json', 'w'), separators=(',', ':'), allow_nan=False)
    meta['events'] = events
    json.dump(meta, open(f'{O}/events.json', 'w'), ensure_ascii=False, separators=(',', ':'))
    print('ウィンドプロファイラのある事例', nwp)
