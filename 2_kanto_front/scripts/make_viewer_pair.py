"""ビューアに「試し: 前線をはさむ隣どうしの2地点の気温差 5 ℃以上」(kanto_pair5_test.py の D・案①)で見た結果をつける。検出の条件は変えない。
毎時(ev_<No>.json の frames と同じ時刻)に、温度傾度の下限なしの前線ライン(前線形成関数 ≥ 1、50 km 以上)を引き、線をはさむ隣どうしの組の気温差(暖気側 − 寒気側。10 km より近い組だけ ℃/10 km)を書き出す。事例ごとに、5 ℃の条件で残るか・落ちる理由をつける。
理由 k: keep = 残る / p0 = 期間中に一度も5 ℃以上にならない / p1 = 5 ℃以上が続くのが1〜3時間 / p2 = 4〜5時間 / p3 = 6時間以上続くが、総観規模の前線の形で外れる。続いた時間は、検出と同じく海からの風も満たす時刻で数え、1時間の途切れは可
入力: <data>/pair5_lines.csv.gz(kanto_pair5_test.py の出力。NB = D)
出力: <viewer>/pair.json = {n: {k: 数}, e: {No: {k, run 一番長く続いた時間, h5 期間中の5 ℃以上の時間, h 期間の時間, f: [[最大の差×10, 海からの風, [[地点, 地点, 差×10(切り捨て)], …], [線の点, …]], …]}}}、<data>/pair5_reasons.csv
使い方: python3 make_viewer_pair.py <hourly.pkl> <地点.csv> <data> <viewer>"""
import sys, json, pickle
A_ = sys.argv[1:5]; sys.argv = sys.argv[:5] + ['D']
from multiprocessing import Pool
import numpy as np, pandas as pd
import kanto_grid as K, kanto_front_line as FL, kanto_profile_runs as PR, kanto_pair5_test as Q
from kanto_profile_eval import events
from kanto_common import load_stations
V5 = 5.0


def one(t):
    if t not in AT.index: return t, None, 0, [], []
    T, V, U = (D.loc[t].values.astype(float) for D in (AT, AV, AU)); o, P = {}, []
    for m in FL.lines(*(K.interp(xy, z, mask) for z in (T, V, U)), [0.0], 50):
        q, n = m['xy'], m['wn']; d = np.hypot(xy[:, None, 0] - q[None, :, 0], xy[:, None, 1] - q[None, :, 1]); j = d.argmin(1); s = np.sign(((xy - q[j]) * n[j]).sum(1)); s[(j < 2) | (j > len(q) - 3) | ~np.isfinite(T)] = 0
        for k in np.flatnonzero(s[A] * s[B] < 0): v = round(float((T[A[k]] - T[B[k]]) * s[A[k]] / min(DS[k], 10) * 10), 3); key = (int(A[k]), int(B[k])); o[key] = max(v, o.get(key, -99))
        z = np.r_[q[::2], q[-1:]] if len(q) % 2 == 0 else q[::2]; P.append([[round(float(a / K.KX + 140), 3), round(float(b / K.KY + 36), 3)] for a, b in z])
    return t, (max(o.values()) if o else None), len(P), [[*k, int(np.floor(v * 10 + 1e-6))] for k, v in o.items()], P


if __name__ == '__main__':
    HP, SPT, D, VW = A_; M = json.load(open(f'{VW}/events.json')); ids = [e['id'] for e in M['events'] if e['id'] <= 300]; F = {i: [f['t'] for f in json.load(open(f'{VW}/ev_{i}.json'))['frames']] for i in ids}; f = PR.flags(D); I = f.index; w = f.sea_cho | f.sea_tat
    P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; assert [s['n'].split('（')[0] for s in M['st']] == [n.split('（')[0] for n in N]; xy = K.station_xy(S, N); mask = K.make_mask(xy); A, B = np.triu_indices(len(N), 1); k = Q.pairs(xy); A, B = A[k], B[k]; DS = np.hypot(*(xy[A] - xy[B]).T)
    g = lambda c: pd.DataFrame({n: P[n][~P[n].index.duplicated()][c]['2009-10-31':'2025-04-02'] for n in N}); AT, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); del P; AV, AU = ((-ws * fn(wd)).mask(ws == 0, 0.0) for fn in (np.cos, np.sin))
    X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); X = X[X.event <= 300]; T = sorted({pd.Timestamp(t) for v in F.values() for t in v} | {t for e in X.itertuples() for t in pd.date_range(e.start - pd.Timedelta('3h'), e.end + pd.Timedelta('3h'), freq='h')})
    with Pool(4) as p: R = {r[0]: r[1:] for r in p.map(one, T, chunksize=50)}
    # 5 ℃の条件で事例を作り直す(全期間。kanto_pair5_test.py が書き出した線の表から)
    L = pd.read_csv(f'{D}/pair5_lines.csv.gz', parse_dates=['t']); G = L[(L.k == 0) & (L.c1 >= V5)]; Q.f, Q.I, Q.w = f, I, w.values; E = Q.det(G); on = w.values & np.asarray(I.isin(G.t)); Z = events(on, I, 1); hit = lambda q, e: q[(q.start <= e.end) & (q.end >= e.start)]; O, out = [], {}
    for e in X.itertuples():
        t = pd.date_range(e.start, e.end, freq='h'); h5 = sum((R[a][0] or -9) >= V5 for a in t); z = hit(Z, e); run = int(((z.end - z.start) / pd.Timedelta('1h') + 1).max()) if len(z) else 0; k = 'keep' if len(hit(E, e)) else 'p3' if run >= 6 else 'p0' if run == 0 else 'p1' if run <= 3 else 'p2'; md = np.median([R[a][0] for a in t if R[a][0] is not None])
        O.append((e.event, k, len(t), h5, run, round(md, 1))); out[e.event] = dict(k=k, run=run, h5=h5, h=len(t), f=[[None if R[a][0] is None else int(np.floor(R[a][0] * 10 + 1e-6)), int(bool(w.get(a, False))), R[a][2], R[a][3]] for a in map(pd.Timestamp, F[e.event])])
    O = pd.DataFrame(O, columns=['event', 'reason', 'hours', 'h5', 'run', 'median']); O.to_csv(f'{D}/pair5_reasons.csv', index=False); n = O.reason.value_counts().to_dict(); json.dump(dict(n=n, e=out), open(f'{VW}/pair.json', 'w'), separators=(',', ':')); print(n, len(E)); m = L[L.k == 0].groupby('t').c1.max(); q = [(R[a][0], m.get(a)) for e in X.itertuples() for a in pd.date_range(e.start, e.end, freq='h') if a in m.index and m.get(a) == m.get(a)]; print('検出の表との差の最大', max(abs(a - b) for a, b in q if a is not None), len(q), '片方だけ欠測', sum(a is None for a, b in q)); print(O.groupby('reason')[['hours', 'h5', 'run', 'median']].median())
