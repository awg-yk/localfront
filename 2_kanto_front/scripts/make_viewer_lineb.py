"""ビューアに、試しの線「案B = 線に沿った F(前線形成関数)の合計が一番大きい等温線」(kanto_single_isotherm_test.py)を重ねるためのデータを作る(2026-12-28、ユーザー。採用していない)。
出力: <viewer>/lineb.json = {step: 点の間隔 km, t: {時刻: [等温線の温度, 5 ℃以上の組と交わるか, 長さ km, 線をはさむ組の最大×10(切り捨て。なければ null), [経度×1000, 緯度×1000, …(2点目からは前の点との差)]]}}。線がない時刻は入れない。
  <viewer>/events.json の事例に bg = 1(案B にすると、①〜③を6時間以上満たす期間がなくなる事例)をつける。
使い方: python3 make_viewer_lineb.py <hourly.pkl> <地点.csv> <data> <viewer> <kanto_single_isotherm_test.py の出力.pkl>"""
import sys, json, pickle
from multiprocessing import get_context
import numpy as np, pandas as pd
import kanto_grid as K, kanto_front_line as FL, kanto_strong_lines as SL, kanto_single_isotherm_test as X
from kanto_common import load_stations
from kanto_profile_eval import events

if __name__ == '__main__':
    HP, SPT, D, VW, LP = sys.argv[1:6]; M = json.load(open(f'{VW}/events.json')); H = pd.DatetimeIndex(sorted({pd.Timestamp(f['t']) for e in M['events'] for f in json.load(open(f"{VW}/ev_{e['id']}.json"))['frames']}))
    P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; X.xy = xy = K.station_xy(S, N); X.mask = K.make_mask(xy); A, B = np.triu_indices(len(N), 1); q = SL.neighbours(xy); X.A, X.B = A[q], B[q]; X.d = np.hypot(*(xy[X.A] - xy[X.B]).T)
    g = lambda k: np.array([P[n][k].reindex(H).values for n in N], float).T; X.TT, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); X.VV, X.UU = -ws * np.cos(wd), -ws * np.sin(wd); X.VV[ws == 0] = X.UU[ws == 0] = 0.0; del P
    with get_context('fork').Pool(4) as p: R = p.map(X.one, range(len(H)), chunksize=16)
    L = pickle.load(open(LP, 'rb')); o = {}; same = []
    for i, r in R:
        if H[i] in L: same.append([(m['c'], round(m['len'], 2)) for m in r['B']] == [(m['c'], round(m['len'], 2)) for m in L[H[i]]['B']])
        if not r['B']: continue
        m = r['B'][0]; z = m['xy'][np.unique(np.r_[np.arange(0, len(m['xy']), 2), len(m['xy']) - 1])]; z = np.round(np.c_[z[:, 0] / K.KX + 140, z[:, 1] / K.KY + 36] * 1000).astype(int); z = np.r_[z[:1], np.diff(z, axis=0)]
        o[H[i].strftime('%Y-%m-%d %H:%M')] = [m['c'], int(m['dt'] >= SL.T_MIN), round(m['len']), int(np.floor(m['dt'] * 10 + 1e-6)) if m['dt'] == m['dt'] else None, z.ravel().tolist()]
    json.dump(dict(step=2 * FL.STEP, t=o), open(f'{VW}/lineb.json', 'w'), separators=(',', ':'))
    on = pd.Series(False, pd.date_range('2009-11-01', '2025-04-01', freq='h'))
    for t, r in L.items(): on[t] = any(m['dt'] >= SL.T_MIN for m in r['B'])
    V = events(on.values, on.index, 6); E = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end']); gone = {int(e.event) for e in E.itertuples() if not ((V.start <= e.end) & (V.end >= e.start)).any()}
    for e in M['events']: e.pop('bg', None); e.update({'bg': 1} if e['id'] in gone else {})
    json.dump(M, open(f'{VW}/events.json', 'w'), ensure_ascii=False, separators=(',', ':')); print('時刻', len(H), '線がある', len(o), '5 ℃以上', sum(v[1] for v in o.values()), '前の計算と同じ', all(same), len(same), '消える', len(gone), sorted(gone))
