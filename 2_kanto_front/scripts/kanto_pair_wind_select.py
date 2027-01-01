"""③を線を引く道具だけにする案(2027-01-01、ユーザーの案)。事例は地点の観測だけで選ぶ:
  ① 銚子か館山に海からの風 5 m/s 以上(今と同じ)
  ② 隣どうしの2地点(ドロネー、40 km 以内、10 km より近い組は ℃/10 km)で 5 ℃以上の組が1本以上あり、その組の暖かい側の地点だけに海からの風がある(南風か東風の成分が、暖かい側で1 m/s以上、冷たい側で1 m/s未満)
  ①②が同時に6時間以上(1時間の途切れは可)。
そのあと、③ 今と同じ引き方の線(長さの下限だけ LMIN km に下げる)を、選んだ時刻に引く。
出力: <out>.pkl = (事例の表, 毎時の表)。使い方: python3 kanto_pair_wind_select.py <hourly.pkl> <地点.csv> <data> <out.pkl> [LMIN]"""
import sys, pickle
HP, SPT, D, OUT = sys.argv[1:5]; LMIN = float(sys.argv[5]) if len(sys.argv) > 5 else 10.0
import numpy as np, pandas as pd
from multiprocessing import Pool
import kanto_grid as K, kanto_front_line as FL, kanto_profile_runs as PR, kanto_profile_events as PE, kanto_strong_lines as SL
from kanto_profile_eval import events
from kanto_common import load_stations
c0 = FL.candidates; FL.candidates = lambda p, *a: c0(p, LMIN)
if __name__ == '__main__':
    f = PR.flags(D); H = f.index; w = (f.sea_cho | f.sea_tat).values; P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = np.asarray(K.station_xy(S, N), float); g = lambda k: np.array([P[n][k][~P[n].index.duplicated()].reindex(H).values for n in N], float).T
    T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); del P; V, U = np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd)); A, B = np.triu_indices(len(N), 1); k = SL.neighbours(xy); A, B = A[k], B[k]; DS = np.hypot(*(xy[A] - xy[B]).T)
    d = T[:, A] - T[:, B]; v = np.nan_to_num((np.abs(d) / np.minimum(DS, 10) * 10).round(3)) >= 5; h, c, r = np.where(d > 0, A, B), np.where(d > 0, B, A), np.arange(len(T))[:, None]; W = ((V[r, h] >= 1) & (V[r, c] < 1)) | ((-U[r, h] >= 1) & (-U[r, c] < 1)); nw = (v & W).sum(1); on = w & (nw >= 1)
    E = events(on, H, 6); m = np.zeros(len(H), bool); eid = np.full(len(H), -1)
    for i, (a, b) in enumerate(zip(E.start, E.end)): s = slice(H.get_loc(a), H.get_loc(b) + 1); m[s] = True; eid[s] = i
    PR.A, PR.B, PR.DS, PR.T, PR.Vs, PR.Us, PR.xy, PR.mask, PR.SL = A, B, DS, T, V, U, xy, K.make_mask(xy), SL; q = np.flatnonzero(m)
    with Pool(4) as p:
        o = p.map(PR.one, q, chunksize=16); C = [[] for _ in H]
        for i, x in zip(q, o): C[i] = x
        R = PR.choose(C, m, p)
    L = pd.DataFrame(dict(eid=eid, on=on, nw=nw, n=v.sum(1)), index=H)[m]; z = {H[k]: C[k][x[0]] for k, x in R.items() if x[2] == 1}; L['len'] = [z[t]['len'] if t in z else np.nan for t in L.index]; L['lon'] = [z[t]['lon'] if t in z else np.nan for t in L.index]; L['lat'] = [z[t]['lat'] if t in z else np.nan for t in L.index]; L['cand'] = [max((x['len'] for x in C[k]), default=np.nan) for k in q]
    top = pd.Series([max(((N[h[i, j]], N[c[i, j]]) for j in np.flatnonzero(v[i] & W[i])), key=lambda x: 0, default=('', '')) for i in q], L.index); L['pair'] = top; L['topd'] = [float(np.nanmax(np.where(v[i] & W[i], np.abs(d[i]), np.nan))) if nw[i] else np.nan for i in q]; pickle.dump((E, L, [[(N[h[i, j]], N[c[i, j]]) for j in np.flatnonzero(v[i] & W[i])] for i in q], {t: x['q'] for t, x in z.items()}), open(OUT, 'wb')); print('事例', len(E), ' 時刻', int(m.sum()), ' 線あり', len(z))
