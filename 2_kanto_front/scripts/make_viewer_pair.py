"""ビューアに、隣どうしの2地点の気温差をつける。気温差の条件(関東のどこかの組で 5 ℃以上。毎時の条件。kanto_profile_events.py)が期間のうち何時間あったかと、前線ラインをはさむ組の毎時の気温差(参考)。
毎時(ev_<No>.json の frames と同じ時刻)に前線ラインを引き、線をはさむ隣どうし(kanto_pair5_test.py の D)の組の気温差(暖気側 − 寒気側。10 km より近い組だけ ℃/10 km)を書き出す。論文の方法の CAD(1001〜)のほかの全事例。
出力: <viewer>/pair.json = {e: {No: {a 期間中のどこかの最大×10, ha どこかで5 ℃以上の時間, h5 線をはさむ組で5 ℃以上の時間, h 期間の時間, m 線をはさむ組の期間中の最大×10, f: [[最大の差×10, 海からの風, [[地点, 地点, 差×10(切り捨て)], …]], …]}}}
使い方: python3 make_viewer_pair.py <hourly.pkl> <地点.csv> <data> <viewer>"""
import sys, json, pickle
A_ = sys.argv[1:5]; sys.argv = sys.argv[:5] + ['D']
from multiprocessing import Pool
import numpy as np, pandas as pd
import kanto_grid as K, kanto_front_line as FL, kanto_profile_runs as PR, kanto_pair5_test as Q
from kanto_common import load_stations
from kanto_event_select import T_MIN, pair_max
fl = lambda v: int(np.floor(v * 10 + 1e-6))


def one(t):
    if t not in AT.index: return t, None, []
    T, V, U = (D.loc[t].values.astype(float) for D in (AT, AV, AU)); o = {}
    for m in FL.lines(*(K.interp(xy, z, mask) for z in (T, V, U)), [G13], 50):
        q, n = m['xy'], m['wn']; d = np.hypot(xy[:, None, 0] - q[None, :, 0], xy[:, None, 1] - q[None, :, 1]); j = d.argmin(1); s = np.sign(((xy - q[j]) * n[j]).sum(1)); s[(j < 2) | (j > len(q) - 3) | ~np.isfinite(T)] = 0
        for k in np.flatnonzero(s[A] * s[B] < 0): v = round(float((T[A[k]] - T[B[k]]) * s[A[k]] / min(DS[k], 10) * 10), 3); key = (int(A[k]), int(B[k])); o[key] = max(v, o.get(key, -99))
    return t, (max(o.values()) if o else None), [[*k, fl(v)] for k, v in o.items()]


if __name__ == '__main__':
    HP, SPT, D, VW = A_; M = json.load(open(f'{VW}/events.json')); X = pd.DataFrame([(e['id'], pd.Timestamp(e['start']), pd.Timestamp(e['end'])) for e in M['events'] if e['cls'] != 'cadoh'], columns=['event', 'start', 'end']); F = {i: [pd.Timestamp(f['t']) for f in json.load(open(f'{VW}/ev_{i}.json'))['frames']] for i in X.event}; f = PR.flags(D); w = f.sea_cho | f.sea_tat; G13 = PR.threshold(D)
    P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; assert [s['n'].split('（')[0] for s in M['st']] == [n.split('（')[0] for n in N]; xy = K.station_xy(S, N); mask = K.make_mask(xy); A, B = np.triu_indices(len(N), 1); k = Q.pairs(xy); A, B = A[k], B[k]; DS = np.hypot(*(xy[A] - xy[B]).T)
    g = lambda c: pd.DataFrame({n: P[n][~P[n].index.duplicated()][c]['2009-10-31':'2025-04-02'] for n in N}); AT, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); del P; AV, AU = ((-ws * fn(wd)).mask(ws == 0, 0.0) for fn in (np.cos, np.sin))
    with Pool(4) as p: R = {r[0]: r[1:] for r in p.map(one, sorted({t for v in F.values() for t in v}), chunksize=50)}
    out = {}; X['a'] = pair_max(D, X); any5 = pd.read_csv(f'{D}/pair5_any.csv.gz', parse_dates=['t']).set_index('t')['dt'] >= T_MIN
    for e in X.itertuples():
        v = [R[t][0] for t in pd.date_range(e.start, e.end, freq='h') if R[t][0] is not None]; h5 = sum(x >= T_MIN for x in v); out[e.event] = dict(a=fl(e.a), ha=int(any5[e.start:e.end].sum()), h5=h5, h=int((e.end - e.start) / pd.Timedelta('1h')) + 1, m=fl(max(v)) if v else None, f=[[None if R[t][0] is None else fl(R[t][0]), int(bool(w.get(t, False))), R[t][1]] for t in F[e.event]])
    json.dump(dict(e=out), open(f'{VW}/pair.json', 'w'), separators=(',', ':')); print(len(out), '事例')
    L = pd.read_csv(f'{D}/pair5_lines.csv.gz', parse_dates=['t']); m = L[L.k == 1].groupby('t').c1.max(); q = [(R[t][0], m[t]) for t in m.index if t in R and m[t] == m[t]]; print('検出の表との差の最大', max(abs(a - b) for a, b in q), len(q))
