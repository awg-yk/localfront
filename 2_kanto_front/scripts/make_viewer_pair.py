"""ビューアに、検出の条件② 気温と風がどちらも不連続な組(kanto_pair_count.py)をつける。毎時(ev_<No>.json の frames と同じ時刻)に、数えた組を書き出す。論文の方法の CAD(1001〜)も含む全事例。
ev_<No>.json の lines に ok をつける(全事例): 1 = 事例の線として選んだ線(5 ℃以上の組と少なくとも1つ交わる)、0 = 5 ℃以上の組と交わらない線、-1 = 5 ℃以上の組と交わるが、前後の線から20 kmより離れているので選ばれない線(kanto_profile_runs.py)。画面では、ok = 1 で、その時刻に ①② を満たす線を実線、ほかを点線で描く。c = 等温線の温度。make_viewer_events.py・add_slp のあと、pack_viewer.py の前に動かす。
出力: <viewer>/pair.json = {e: {No: {hm 条件を満たす時刻の数, h 期間の時間, m 組の数の期間中の最大, f: [[組の数(この時刻の観測がなければ null), 海からの風があるか, [[暖かい側の地点, 冷たい側の地点], …] 数えた組, 条件を満たすか(①② を満たし、それが6時間以上続く期間の中)], …]}}, nb: [[地点, 地点, 距離 km, 条件②に使う組か], …] 隣どうしの組すべて(気温差は画面で計算する。使う組 = 北緯36.5度より南の地点で作った網。0 = 北の地点を含む組で、表示だけ)}
使い方: python3 make_viewer_pair.py <hourly.pkl> <地点.csv> <data> <viewer>"""
import sys, json, pickle
A_ = sys.argv[1:5]; sys.argv = sys.argv[:5] + ['D']
from multiprocessing import Pool
import numpy as np, pandas as pd
import kanto_grid as K, kanto_front_line as FL, kanto_profile_runs as PR, kanto_pair5_test as Q, kanto_pair_count as PC
from kanto_common import load_stations
from kanto_event_select import T_MIN
fl = lambda v: int(np.floor(v * 10 + 1e-6))


def one(t):
    if t not in AT.index: return t, None, [], []
    T, V, U = (D.loc[t].values.astype(float) for D in (AT, AV, AU)); z5 = []; pk = PICK.get(t)
    for m in FL.lines(*(K.interp(xy, z, mask) for z in (T, V, U)), pick=pk):
        s = Q.sides(xy, A, B, m); k = (s != 0) & np.isfinite(T[A] - T[B]); hi = k.any() and ((T[A] - T[B]) * s / np.minimum(DS, 10) * 10)[k].max().round(3) >= T_MIN; z5.append((round(m['len']), 0 if not hi else 1 if pk is not None else -1, m['c']))
    _, _, ok, h, c = PC.counted(T[None], V[None], U[None], np.asarray(xy, float), A2, B2); k = np.flatnonzero(ok[0]); return t, len(k), [[int(h[0, q]), int(c[0, q])] for q in k], z5


if __name__ == '__main__':
    HP, SPT, D, VW = A_; M = json.load(open(f'{VW}/events.json')); X = pd.DataFrame([(e['id'], pd.Timestamp(e['start']), pd.Timestamp(e['end'])) for e in M['events']], columns=['event', 'start', 'end']); F = {i: [pd.Timestamp(f['t']) for f in json.load(open(f'{VW}/ev_{i}.json'))['frames']] for i in X.event}; f = PR.flags(D); w = f.sea_cho | f.sea_tat; MET = PC.met(w, PC.read(D).n); G13 = PR.threshold(D); PICK = FL.picks(D)
    P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; assert [s['n'].split('（')[0] for s in M['st']] == [n.split('（')[0] for n in N]; xy = K.station_xy(S, N); mask = K.make_mask(xy); A, B = np.triu_indices(len(N), 1); k = Q.pairs(xy); A, B = A[k], B[k]; DS = np.hypot(*(xy[A] - xy[B]).T); A2, B2 = PC.net(S, N, xy)
    g = lambda c: pd.DataFrame({n: P[n][~P[n].index.duplicated()][c]['2009-10-31':'2025-04-02'] for n in N}); AT, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); del P; AV, AU = ((-ws * fn(wd)).mask(ws == 0, 0.0) for fn in (np.cos, np.sin))
    with Pool(4) as p: R = {r[0]: r[1:] for r in p.map(one, sorted({t for v in F.values() for t in v}), chunksize=50)}
    out = {}; n = h = 0
    for i, ts in F.items():
        p = f'{VW}/ev_{i}.json'; d = json.load(open(p))
        for f_, t in zip(d['frames'], ts):
            assert [l['len'] for l in f_['lines']] == [a[0] for a in R[t][2]], (i, t)
            for l, (_, ok, c) in zip(f_['lines'], R[t][2]): l['ok'] = ok; l['c'] = c; n += 1; h += ok == 1
        json.dump(d, open(p, 'w'), ensure_ascii=False, separators=(',', ':'))
    print('線', n, ' 選んだ線', h)
    for e in X.itertuples():
        v = [R[t][0] for t in pd.date_range(e.start, e.end, freq='h') if R[t][0] is not None]; out[e.event] = dict(hm=int(MET[e.start:e.end].sum()), h=int((e.end - e.start) / pd.Timedelta('1h')) + 1, m=int(max(v)) if v else 0, f=[[R[t][0], int(bool(w.get(t, False))), R[t][1], int(bool(MET.get(t, False)))] for t in F[e.event]])
    json.dump(dict(e=out, nb=[[int(a), int(b), round(float(np.hypot(*(xy[a] - xy[b]))), 2), u] for a, b, u in [*((a, b, 1) for a, b in zip(A2, B2)), *((a, b, 0) for a, b in zip(A, B) if max(S[N[a]][0], S[N[b]][0]) >= PC.LAT_MAX)]], lat=PC.LAT_MAX, nmin=PC.N_MIN), open(f'{VW}/pair.json', 'w'), separators=(',', ':')); print(len(out), '事例')
    q = PC.read(D).n; print('検出の表との差の最大', max(abs((R[t][0] or 0) - q[t]) for t in R if t in q.index))
