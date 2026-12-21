"""11〜3月と同じ検出条件(温度傾度 = 11〜3月の上位5%(nm_runs.npz の thrs[1] を読む)、長さ50 km、風の差(南風成分か東風成分で暖かい側が2 m/s以上強い)、3時間以上)を、
4〜10月にもそのまま当てはめて事例を数える。月別の比較(12か月)のための計算。
期間: 2010〜2025年の4〜10月(16年)。11〜3月の結果(nm_events_base.csv、16冬)と、1年あたりの事例数で比べる。
出力: nm_events_other.csv(start, end, dur, month)
     nm_events_other_clear.csv(明瞭な前線と同じ条件 = 上位3%(thrs[2])・50 km・風の差・6時間以上。2026-12-21 追加)
使い方: python3 kanto_nm_run_other.py <hourly.pkl> <stations.csv> <data>
"""
import sys, pickle
import numpy as np, pandas as pd
from multiprocessing import Pool
import kanto_grid as K
from kanto_common import load_stations
from kanto_grid_cells import event_spans

THR = None                       # 11〜3月の上位5%。main で nm_runs.npz から読む
THR3 = None                      # 11〜3月の上位3%(明瞭な前線)
LMIN, DVMIN, DUR = 50.0, 2.0, 3
MONTHS = (4, 5, 6, 7, 8, 9, 10)


def front_hours(y):
    names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
    T = pd.DataFrame({n: A[n].temp for n in names}).loc[f'{y}-04-01 01:00':f'{y}-11-01 00:00']
    T = T[T.index.month.isin(MONTHS)]
    ws = pd.DataFrame({n: A[n].ws for n in names}).loc[T.index]; wd = pd.DataFrame({n: A[n].wd for n in names}).loc[T.index]
    Vs = -ws * np.cos(np.radians(wd)); Vs[ws == 0] = 0.0
    Us = -ws * np.sin(np.radians(wd)); Us[ws == 0] = 0.0      # 西風成分 u(東風成分は −u)
    out, out3 = [], []
    for t in T.index:
        F = K.interp(xy, T.loc[t].values, mask); G, TFP, nx, ny = K.gradients(F)
        V = K.interp(xy, Vs.loc[t].values, mask); U = K.interp(xy, Us.loc[t].values, mask)
        if any(r['len_km'] >= LMIN and K.wind_ok(r) for r in K.front_runs(G, TFP, nx, ny, V, THR, 30.0, U=U)):
            out.append(t)
            if any(r['len_km'] >= LMIN and K.wind_ok(r) for r in K.front_runs(G, TFP, nx, ny, V, THR3, 30.0, U=U)):
                out3.append(t)
    return y, out, out3


if __name__ == '__main__':
    A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); O = sys.argv[3]
    THR, THR3 = (float(x) for x in np.load(f'{O}/nm_runs.npz')['thrs'][1:3]); print('しきい値', THR, THR3, flush=True)
    YS = range(2010, 2026)
    hrs, hrs3 = [], []
    with Pool(4) as p:
        for y, h, h3 in p.imap_unordered(front_hours, YS):
            hrs += h; hrs3 += h3; print(y, len(h), len(h3), flush=True)
    IDX = pd.date_range('2010-04-01 01:00', '2025-11-01 00:00', freq='h')
    front = pd.Series(IDX.isin(pd.DatetimeIndex(hrs)) & IDX.month.isin(MONTHS), index=IDX)
    E = pd.DataFrame([dict(start=a, end=b, dur=int((b - a) / pd.Timedelta('1h')) + 1, month=a.month, band=a.hour // 6)
                      for a, b in event_spans(front, DUR, 1)])
    E.to_csv(f'{O}/nm_events_other.csv', index=False, date_format='%Y-%m-%d %H')
    front3 = pd.Series(IDX.isin(pd.DatetimeIndex(hrs3)) & IDX.month.isin(MONTHS), index=IDX)
    E3 = pd.DataFrame([dict(start=a, end=b, dur=int((b - a) / pd.Timedelta('1h')) + 1, month=a.month, band=a.hour // 6)
                       for a, b in event_spans(front3, 6, 1)])
    E3.to_csv(f'{O}/nm_events_other_clear.csv', index=False, date_format='%Y-%m-%d %H')
    print('明瞭な前線の条件の事例', len(E3))
    print('事例', len(E)); print(E.groupby('month').size())
