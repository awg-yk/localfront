"""ビューアに、隣どうしの2地点の気温差をつける。前線ラインをはさむ組の毎時の気温差と、5 ℃以上(気温差の条件。kanto_profile_events.py)が期間のうち何時間あったか。
毎時(ev_<No>.json の frames と同じ時刻)に前線ラインを引き、線をはさむ隣どうし(kanto_pair5_test.py の D、sides = 結ぶ線分が線と交わる)の組の気温差(暖気側 − 寒気側。10 km より近い組だけ ℃/10 km)を書き出す。論文の方法の CAD(1001〜)のほかの全事例。
ev_<No>.json の lines に ok をつける(全事例。1001〜も): 1 = ②③を満たす線(5 ℃以上の組と少なくとも1つ交わる)、0 = 5 ℃以上の組と交わらない線、-1 = 5 ℃以上の組と交わるが、前後の線から20 kmより離れているので選ばれない線(kanto_profile_runs.py)。画面では、ok = 1 で海からの風(①)もある時刻の線を実線、ほかを点線で描く(2026-12-31、ユーザー。前は ok = 1 だけを描いていた)。c = 等温線の温度。地図に出す組は、描く線と交わるもの(点線の線も含む)。make_viewer_events.py・add_slp のあと、pack_viewer.py の前に動かす。
出力: <viewer>/pair.json = {e: {No: {h5 線をはさむ組で5 ℃以上の時間, h 期間の時間, m 線をはさむ組の期間中の最大×10, f: [[最大の差×10(描かない線も含む), 海からの風, [[地点, 地点, 差×10(切り捨て)], …]], …]}}, nb: [[地点, 地点, 距離 km], …] 隣どうしの組すべて(線と交わらない組も。気温差は画面で計算する)}
使い方: python3 make_viewer_pair.py <hourly.pkl> <地点.csv> <data> <viewer>"""
import sys, json, pickle
A_ = sys.argv[1:5]; sys.argv = sys.argv[:5] + ['D']
from multiprocessing import Pool
import numpy as np, pandas as pd
import kanto_grid as K, kanto_front_line as FL, kanto_profile_runs as PR, kanto_pair5_test as Q
from kanto_common import load_stations
from kanto_event_select import T_MIN
fl = lambda v: int(np.floor(v * 10 + 1e-6))


def one(t):
    if t not in AT.index: return t, None, [], []
    T, V, U = (D.loc[t].values.astype(float) for D in (AT, AV, AU)); o, w, z5 = {}, {}, []
    pk = PICK.get(t)
    for m in FL.lines(*(K.interp(xy, z, mask) for z in (T, V, U)), [G13], 50, pick=pk):
        s = Q.sides(xy, A, B, m.get('base', m)); q = {}
        for k in np.flatnonzero((s != 0) & np.isfinite(T[A] - T[B])): v = round(float((T[A[k]] - T[B[k]]) * s[k] / min(DS[k], 10) * 10), 3); key = (int(A[k]), int(B[k])); q[key] = v
        hi = bool(q) and max(q.values()) >= T_MIN; ok = 0 if not hi else 1 if pk is not None else -1; z5.append((round(m['len']), ok, m['c']))
        for key, v in q.items():
            o[key] = max(v, o.get(key, -99))
            w[key] = max(v, w.get(key, -99))
    if pk is None and o and max(o.values()) >= T_MIN: o = {}     # 5 ℃以上でも、前後の線から離れているので使わない線
    return t, (max(o.values()) if o else None), [[*k, fl(v)] for k, v in w.items()], z5


if __name__ == '__main__':
    HP, SPT, D, VW = A_; M = json.load(open(f'{VW}/events.json')); X = pd.DataFrame([(e['id'], pd.Timestamp(e['start']), pd.Timestamp(e['end'])) for e in M['events']], columns=['event', 'start', 'end']); F = {i: [pd.Timestamp(f['t']) for f in json.load(open(f'{VW}/ev_{i}.json'))['frames']] for i in X.event}; f = PR.flags(D); w = f.sea_cho | f.sea_tat; G13 = PR.threshold(D); PICK = FL.picks(D)
    P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; assert [s['n'].split('（')[0] for s in M['st']] == [n.split('（')[0] for n in N]; xy = K.station_xy(S, N); mask = K.make_mask(xy); A, B = np.triu_indices(len(N), 1); k = Q.pairs(xy); A, B = A[k], B[k]; DS = np.hypot(*(xy[A] - xy[B]).T)
    g = lambda c: pd.DataFrame({n: P[n][~P[n].index.duplicated()][c]['2009-10-31':'2025-04-02'] for n in N}); AT, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); del P; AV, AU = ((-ws * fn(wd)).mask(ws == 0, 0.0) for fn in (np.cos, np.sin))
    with Pool(4) as p: R = {r[0]: r[1:] for r in p.map(one, sorted({t for v in F.values() for t in v}), chunksize=50)}
    out = {}; n = h = 0
    for i, ts in F.items():
        p = f'{VW}/ev_{i}.json'; d = json.load(open(p))
        for f_, t in zip(d['frames'], ts):
            assert [l['len'] for l in f_['lines']] == [a[0] for a in R[t][2]], (i, t)
            for l, (_, ok, c) in zip(f_['lines'], R[t][2]): l['ok'] = ok; l['c'] = c; n += 1; h += ok == 1
        json.dump(d, open(p, 'w'), ensure_ascii=False, separators=(',', ':'))
    print('線', n, '②③を満たす', h); CO = {e['id'] for e in M['events'] if e['cls'] == 'cadoh'}
    for e in X[~X.event.isin(CO)].itertuples():
        v = [R[t][0] for t in pd.date_range(e.start, e.end, freq='h') if R[t][0] is not None]; h5 = sum(x >= T_MIN for x in v); out[e.event] = dict(h5=h5, h=int((e.end - e.start) / pd.Timedelta('1h')) + 1, m=fl(max(v)) if v else None, f=[[None if R[t][0] is None else fl(R[t][0]), int(bool(w.get(t, False))), R[t][1]] for t in F[e.event]])
    json.dump(dict(e=out, nb=[[int(a), int(b), round(float(d), 2)] for a, b, d in zip(A, B, DS)]), open(f'{VW}/pair.json', 'w'), separators=(',', ':')); print(len(out), '事例')
    L = pd.read_csv(f'{D}/pair5_lines.csv.gz', parse_dates=['t']); m = L[L.k == 1].groupby('t').c1.max(); q = [(R[t][0], m[t]) for t in m.index if t in R and m[t] == m[t]]; print('検出の表との差の最大', max(abs(a - b) for a, b in q), len(q))
