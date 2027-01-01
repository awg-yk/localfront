"""ビューアに、検出の条件② つながった気温差の長さ(kanto_pair_span.py)をつける。毎時(ev_<No>.json の frames と同じ時刻)に、数えた組(隣どうしで 5 ℃以上、暖かい側だけに海からの風)と、同じ地点でつながった組の中で一番遠い2組の中点の距離を書き出す。論文の方法の CAD(1001〜)も含む全事例。
ev_<No>.json の lines に ok をつける(全事例): 1 = 事例の線として選んだ線(5 ℃以上の組と少なくとも1つ交わる)、0 = 5 ℃以上の組と交わらない線、-1 = 5 ℃以上の組と交わるが、前後の線から20 kmより離れているので選ばれない線(kanto_profile_runs.py)。画面では、ok = 1 で、その時刻に ①② を満たす線を実線、ほかを点線で描く。c = 等温線の温度。make_viewer_events.py・add_slp のあと、pack_viewer.py の前に動かす。
出力: <viewer>/pair.json = {e: {No: {h50 条件を満たす時刻の数, h 期間の時間, m 長さの期間中の最大 km, f: [[長さ km(組がなければ null), 海からの風(0 = なし、1 = 6時間続かない期間、2 = 6時間以上続く期間), [[暖かい側の地点, 冷たい側の地点], …] 数えた組, [a, b] 一番遠い2組(数えた組の番号), 一番長いつながりに入る組の番号, 条件を満たすか], …]}}, nb: [[地点, 地点, 距離 km], …] 隣どうしの組すべて(気温差は画面で計算する)}
使い方: python3 make_viewer_pair.py <hourly.pkl> <地点.csv> <data> <viewer>"""
import sys, json, pickle
A_ = sys.argv[1:5]; sys.argv = sys.argv[:5] + ['D']
from multiprocessing import Pool
import numpy as np, pandas as pd
import kanto_grid as K, kanto_front_line as FL, kanto_profile_runs as PR, kanto_pair5_test as Q, kanto_pair_span as PS
from kanto_common import load_stations
from kanto_event_select import T_MIN
fl = lambda v: int(np.floor(v * 10 + 1e-6))


def one(t):
    if t not in AT.index: return t, None, [], None, [], []
    T, V, U = (D.loc[t].values.astype(float) for D in (AT, AV, AU)); z5 = []; pk = PICK.get(t)
    for m in FL.lines(*(K.interp(xy, z, mask) for z in (T, V, U)), pick=pk):
        s = Q.sides(xy, A, B, m); k = (s != 0) & np.isfinite(T[A] - T[B]); hi = k.any() and ((T[A] - T[B]) * s / np.minimum(DS, 10) * 10)[k].max().round(3) >= T_MIN; z5.append((round(m['len']), 0 if not hi else 1 if pk is not None else -1, m['c']))
    _, ok, h, c = PS.warm_sea(T[None], V[None], U[None], A, B, DS); k, d, z, g = PS.span(ok[0], xy, A, B); return (t, None, [], None, z5, []) if z is None else (t, round(d, 2), [[int(h[0, q]), int(c[0, q])] for q in k], [int(i) for i in z], z5, g.tolist())


if __name__ == '__main__':
    HP, SPT, D, VW = A_; M = json.load(open(f'{VW}/events.json')); X = pd.DataFrame([(e['id'], pd.Timestamp(e['start']), pd.Timestamp(e['end'])) for e in M['events']], columns=['event', 'start', 'end']); F = {i: [pd.Timestamp(f['t']) for f in json.load(open(f'{VW}/ev_{i}.json'))['frames']] for i in X.event}; f = PR.flags(D); w = f.sea_cho | f.sea_tat; w6 = PS.met(w, pd.Series(1e9, w.index)); MET = PS.met(w, PS.read(D).span); G13 = PR.threshold(D); PICK = FL.picks(D)
    P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; assert [s['n'].split('（')[0] for s in M['st']] == [n.split('（')[0] for n in N]; xy = K.station_xy(S, N); mask = K.make_mask(xy); A, B = np.triu_indices(len(N), 1); k = Q.pairs(xy); A, B = A[k], B[k]; DS = np.hypot(*(xy[A] - xy[B]).T)
    g = lambda c: pd.DataFrame({n: P[n][~P[n].index.duplicated()][c]['2009-10-31':'2025-04-02'] for n in N}); AT, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); del P; AV, AU = ((-ws * fn(wd)).mask(ws == 0, 0.0) for fn in (np.cos, np.sin))
    with Pool(4) as p: R = {r[0]: r[1:] for r in p.map(one, sorted({t for v in F.values() for t in v}), chunksize=50)}
    out = {}; n = h = 0
    for i, ts in F.items():
        p = f'{VW}/ev_{i}.json'; d = json.load(open(p))
        for f_, t in zip(d['frames'], ts):
            assert [l['len'] for l in f_['lines']] == [a[0] for a in R[t][3]], (i, t)
            for l, (_, ok, c) in zip(f_['lines'], R[t][3]): l['ok'] = ok; l['c'] = c; n += 1; h += ok == 1
        json.dump(d, open(p, 'w'), ensure_ascii=False, separators=(',', ':'))
    print('線', n, ' 選んだ線', h)
    for e in X.itertuples():
        v = [R[t][0] for t in pd.date_range(e.start, e.end, freq='h') if R[t][0] is not None]; out[e.event] = dict(h50=int(MET[e.start:e.end].sum()), h=int((e.end - e.start) / pd.Timedelta('1h')) + 1, m=int(max(v)) if v else None, f=[[R[t][0], int(bool(w.get(t, False))) + int(bool(w6.get(t, False))), R[t][1], R[t][2], R[t][4], int(bool(MET.get(t, False)))] for t in F[e.event]])
    json.dump(dict(e=out, nb=[[int(a), int(b), round(float(d), 2)] for a, b, d in zip(A, B, DS)]), open(f'{VW}/pair.json', 'w'), separators=(',', ':')); print(len(out), '事例')
    q = PS.read(D).span; print('検出の表との差の最大', max(abs((R[t][0] if R[t][0] is not None else -1) - (q[t] if q[t] == q[t] else -1)) for t in R if t in q.index))
