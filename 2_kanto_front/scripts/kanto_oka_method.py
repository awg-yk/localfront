"""岡(2026、修士論文)の局地前線の検出方法①〜⑥を、時別値で再現する。

岡(2026)の条件(2.1節と4.5.1節):
  ① 風の南北成分(南風が正)の +1 m/s の等値線を前線とする。
  ② 34.5〜37.2°N、139〜141°E の陸地の上にある。
     等値線が数本あるときは、はっきりした気温勾配を伴うものを目視で選ぶ。気温は6.5 ℃/km で海面の高さに直す。
  ③ 熊谷と館山の気温差 ΔT が3 ℃以上。
  ④ 館山の風向が東〜南〜西で、風速5 m/s 以上。
  ⑤ 5時間以上続く(1時間の途切れは続いたものとする)。
  ⑥ 移動速度が −50〜50 km/h。
  移動速度 = 前線全体(1本の線)の平均緯度の1時間の変化(南北の速さ、北向きが正)。
  対象期間: 2013年12月〜2023年2月の冬(12〜2月)。総観規模の前線が関東を通った事例は、天気図を目視で見て除く。

この再現の期間: 格子法の事例と同じ 2009/10〜2024/25 の16冬、11〜3月(2009-11-01〜2025-03-31)。
  岡と同じ期間・月(2013/14〜2022/23 の12〜2月)の事例には oka_events.csv の oka_period = 1 を付ける。

この再現での置きかえ(目視の部分を、決まったルールにした):
  - 補間: 格子法と同じ(60地点、0.05°格子、薄板スプライン、観測点の範囲の外は使わない = ほぼ陸地の上)。
  - ΔT = 館山 − 熊谷(どちらも6.5 ℃/km で海面の高さに直す)。館山の方が暖かいときに正。
  - 線の選び方: +1 m/s の等値線のうち長さ20 km(観測点の間隔くらい)以上のものの中から、
    「線の長さ × 線の上の平均の温度傾度」(補正した気温から計算。線に沿って温度傾度を足した値)が最も大きい1本を選ぶ
    (「はっきりした気温勾配を伴う線」の代わり)。平均の温度傾度だけで選ぶと、短い閉じた線や鹿島灘沿いの南北の線が
    選ばれて岡の図12・18・26と合わなかったため、長さも考えるようにした。
  - 平均緯度は、線の長さで重みを付けた平均。
  - 総観規模の前線の除外(目視)は行っていない。
出力: <data>/oka_hourly.csv(③④を満たす時刻の線)、oka_events.csv、oka_summary.md、<figures>/oka_method.png
使い方: python3 kanto_oka_method.py <hourly.pkl> <stations.csv> <data> <figures>
"""
import sys, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.interpolate import RegularGridInterpolator
import kanto_grid as K
from kanto_extend import _contour
from kanto_common import load_stations
from kanto_grid_cells import event_spans

LAPSE, DT_MIN, WS_MIN, LMIN, DUR, VMAX = 6.5, 3.0, 5.0, 20.0, 5, 50.0


def init(hp, sp):
    global A, S, names, xy, mask, alt
    A = pickle.load(open(hp, 'rb')); S = load_stations(sp)
    names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
    alt = np.array([S[n][2] for n in names])


def one(t):
    T = np.array([A[n].temp.get(t, np.nan) for n in names]) + LAPSE * alt / 1000
    ws = np.array([A[n].ws.get(t, np.nan) for n in names]); wd = np.array([A[n].wd.get(t, np.nan) for n in names])
    V = -ws * np.cos(np.radians(wd)); V[ws == 0] = 0.0
    F = K.interp(xy, T, mask); G = K.gradients(F)[0]; Vg = K.interp(xy, V, mask)
    if np.isnan(Vg).all(): return None
    GI = RegularGridInterpolator((K.GY[:, 0], K.GX[0]), G, bounds_error=False, fill_value=np.nan)
    best = None
    for s in _contour(np.where(np.isfinite(Vg), Vg, np.nan), 1.0):
        L = np.hypot(*np.diff(s, axis=0).T).sum()
        if L < LMIN: continue
        g = np.nanmean(GI(s[:, ::-1]))
        if not np.isfinite(g): continue          # 温度傾度を計算できる格子を通らない線は使わない
        if best is None or g * L > best[0] * best[1]: best = (g, L, s)   # 長さ×平均の温度傾度(= 線に沿った温度傾度の合計)が最大の線
    if best is None: return dict(t=t, line=False)
    g, L, s = best; seg = np.hypot(*np.diff(s, axis=0).T); mid = (s[1:, 1] + s[:-1, 1]) / 2
    return dict(t=t, line=True, len_km=L, G=g, lat=float(np.average(mid, weights=seg)) / K.KY + 36,
                lon=float(np.average((s[1:, 0] + s[:-1, 0]) / 2, weights=seg)) / K.KX + 140,
                pts=';'.join(f'{x:.1f},{y:.1f}' for x, y in s[::2]))


if __name__ == '__main__':
    hp, sp, D, Fg = sys.argv[1:5]
    init(hp, sp)
    hrs = pd.date_range('2009-11-01 01:00', '2025-04-01 00:00', freq='h'); hrs = hrs[hrs.month.isin([11, 12, 1, 2, 3])]
    corr = lambda n: A[n].temp.reindex(hrs) + LAPSE * S[n][2] / 1000
    dT = corr('館山') - corr('熊谷')
    tw = A['館山'].reindex(hrs); ok4 = (tw.ws >= WS_MIN) & tw.wd.between(90, 270)
    cond = (dT >= DT_MIN) & ok4
    print('時刻', len(hrs), ' ③を満たす', int((dT >= DT_MIN).sum()), ' ④を満たす', int(ok4.sum()), ' ③④', int(cond.sum()), flush=True)
    with Pool(4, initializer=init, initargs=(hp, sp)) as pool:
        out = [r for r in pool.map(one, list(hrs[cond.values]), chunksize=50) if r]
    H = pd.DataFrame(out); H['dT'] = dT.reindex(H.t).values
    H['V_tateyama'] = (-tw.ws * np.cos(np.radians(tw.wd))).reindex(H.t).values
    H.to_csv(f'{D}/oka_hourly.csv', index=False)
    on = pd.Series(False, index=hrs); on[H.t[H.line]] = True
    win = on.index.year + (on.index.month >= 11)   # 冬の番号(11〜3月で1つ)
    spans = [sp_ for w in sorted(set(win)) for sp_ in event_spans(on[win == w], DUR, 1)]   # 冬をまたいでつながらないように
    Hl = H[H.line].set_index('t')
    rows = []
    for e, (a, b) in enumerate(spans):
        x = Hl.loc[a:b]
        for t0, t1 in zip(x.index[:-1], x.index[1:]):
            if t1 - t0 != pd.Timedelta('1h'): continue
            v = (x.lat[t1] - x.lat[t0]) * K.KY
            if abs(v) <= VMAX: rows.append(dict(event=e, t=t1, v=v, dT=x.dT[t1], V_tateyama=x.V_tateyama[t1]))
    Vt = pd.DataFrame(rows)
    okp = lambda a: int(a.month in (12, 1, 2) and pd.Timestamp('2013-12-01') <= a < pd.Timestamp('2023-03-01 01:00'))
    pd.DataFrame([dict(event=e, start=a, end=b, dur=int((b - a) / pd.Timedelta('1h')) + 1, oka_period=okp(a)) for e, (a, b) in enumerate(spans)]).to_csv(f'{D}/oka_events.csv', index=False)
    Vt.to_csv(f'{D}/oka_speed.csv', index=False)
    print('事例', len(spans), ' 速さの時間', len(Vt))
