"""試し(未採用。2026-12-28、ユーザーの案): 前線ラインを引く範囲を、前線形成関数 > 0 の所から、両端へ延ばす。ビューアに紫の線で重ねる。
選ぶ等温線は今と同じ(kanto_front_line.py)。等温線を端から外へたどり、次に横切る隣どうしの2地点(ドロネー、40 km 以内)で、暖気側の地点の風速が寒気側より大きければそこまで延ばし、そうでなければ止める。風速は観測値そのまま。どちらかの風が欠測の組は飛ばす。最後に、今の線と同じく ±10 km の中の前線形成関数の重心へ寄せる。
画面に描く前線ライン(ev_<No>.json の lines の ok = 1)だけ。事例の判定・速さには使わない。
出力: <viewer>/ext.json = {No: [その時刻の線 [[経度×1000, 緯度×1000], …] か、10 km も延びなければ 0, …(frames と同じ順)]}
使い方: python3 make_viewer_extend.py <hourly.pkl> <地点.csv> <data> <viewer>"""
import sys, json, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from shapely.geometry import LineString
import kanto_grid as K, kanto_front_line as FL, kanto_strong_lines as SL
from kanto_common import load_stations


def walk(X, a, b):
    """X = [(等温線に沿った位置 km, 暖気側の風速のほうが大きいか), …]。範囲 a〜b を、暖気側が大きい組が続く間、両端へ延ばす"""
    X = sorted(X)
    for x, ok in X:
        if x > b:
            if not ok: break
            b = x
    for x, ok in X[::-1]:
        if x < a:
            if not ok: break
            a = x
    return a, b


def one(t):
    T, V, U = (D.loc[t].values.astype(float) for D in (AT, AV, AU)); G = [K.interp(xy, z, mask) for z in (T, V, U)]; L = FL.lines(*G, 0, pick=PICK[t], move=False)
    if not L: return t, None, 0
    m = L[0]; p = FL.prepare(*G); Z = p['T'] - m['c']; f = FL.Field(p['f'].F, Z); near = lambda q: np.median(cKDTree(q).query(m['xy'])[0]); w = min(FL.contour(Z, 0.0, FL.L_MIN, f), key=near)
    assert near(w) < 1, t
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(w, axis=0).T))]; a, b = s[np.sort(cKDTree(w).query(m['xy'][[0, -1]])[1])]; n = FL.normal(w, m['xy'], m['wn']); r = w[:, ::-1]; n *= np.sign(np.nansum(n * np.c_[p['f'].nx(r), p['f'].ny(r)]))
    ls = LineString(w); sp = np.hypot(U, V); X = []
    for i, j in zip(A, B):
        if not (np.isfinite(sp[i]) and np.isfinite(sp[j])): continue
        z = ls.intersection(LineString(xy[[i, j]]))
        for q in ([z] if z.geom_type == 'Point' else [e for e in getattr(z, 'geoms', []) if e.geom_type == 'Point']):
            x = ls.project(q); h, c = (i, j) if (xy[i] - xy[j]) @ n[min(np.searchsorted(s, x), len(w) - 1)] > 0 else (j, i); X.append((x, bool(sp[h] > sp[c])))
    a_, b_ = walk(X, a, b); add = (b_ - a_) - (b - a)
    if add < 10: return t, None, add
    u = (s >= a_ - 1e-6) & (s <= b_ + 1e-6); q = FL.shift(w[u], n[u], p['H']); q = q[np.unique(np.r_[0:len(q):2, len(q) - 1])]; return t, np.c_[np.round((q[:, 0] / K.KX + 140) * 1000), np.round((q[:, 1] / K.KY + 36) * 1000)].astype(int).tolist(), add


if __name__ == '__main__':
    assert walk([(10, True), (20, False), (50, True), (60, True), (70, False), (80, True)], 25, 45) == (25, 60)
    HP, SPT, D, VW = sys.argv[1:5]; ids = [e['id'] for e in json.load(open(f'{VW}/events.json'))['events']]; F = {i: [(pd.Timestamp(f['t']), any(l['ok'] for l in f['lines'])) for f in json.load(open(f'{VW}/ev_{i}.json'))['frames']] for i in ids}; PICK = FL.picks(D)
    P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = K.station_xy(S, N); mask = K.make_mask(xy); A, B = np.triu_indices(len(N), 1); k = SL.neighbours(xy); A, B = A[k], B[k]
    g = lambda c: pd.DataFrame({n: P[n][~P[n].index.duplicated()][c]['2009-10-31':'2025-04-02'] for n in N}); AT, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); del P; AV, AU = ((-ws * fn(wd)).mask(ws == 0, 0.0) for fn in (np.cos, np.sin))
    H = sorted({t for v in F.values() for t, ok in v if ok})
    with Pool(4) as p: R = {t: (q, a) for t, q, a in p.imap(one, H, chunksize=20)}
    json.dump({i: [(R[t][0] or 0) if ok else 0 for t, ok in v] for i, v in F.items()}, open(f'{VW}/ext.json', 'w'), separators=(',', ':')); a = np.array([x[1] for x in R.values()]); print('描く線の時刻', len(H), '10 km 以上延びる', (a >= 10).sum(), f'{np.mean(a >= 10):.0%}', '延びる長さの中央値', np.median(a[a >= 10]).round())
