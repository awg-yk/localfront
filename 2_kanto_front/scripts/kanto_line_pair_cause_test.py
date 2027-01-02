"""数えた組の所に候補の線がない理由を調べる(kanto_line_pair_match_test.py の続き)。候補の決まりを1つずつ変えて引き直し、数えた組を選んだ線・どれかの候補が横切る割合を比べる。
使い方: python3 kanto_line_pair_cause_test.py <hourly.pkl> <地点.csv> <data> <match_test の出力.pkl> <A か all> <線の出力.pkl か ''> [案 …]"""
import sys, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_front_line as FL, kanto_pair_count as PC, kanto_profile_runs as PR
from kanto_common import load_stations
from kanto_line_pair_match_test import crossed
VAR = {'今': {}, '風の境目を0 m/sに': dict(W_LV=0.0), '熊谷の決まりなし': dict(behind=lambda f, q, n: False), '52地点だけで補間': dict(st=1), '風0・52地点': dict(W_LV=0.0, st=1), '風0・52地点・熊谷なし': dict(W_LV=0.0, st=1, behind=lambda f, q, n: False), '風の境目を問わない': dict(border=lambda q, n, I: np.ones(len(q), bool))}


def one(i):
    """時刻 i の候補。数えた組を横切る数、中点から20 km超の数"""
    k = USE if ST else np.arange(len(N)); F, v, u = (K.interp(xy[k], z[i][k], MASK[ST]) for z in (T, V, U)); j = np.flatnonzero(ok[i]); a, b = h[i, j], c[i, j]
    if np.isnan(F).all() or np.isnan(v).all(): return []
    return [(FL.total(m), m['xy'][::2].astype(np.float32), x, int((cKDTree(m['xy']).query((xy[a] + xy[b]) / 2)[0] > 20).sum())) for m in FL.candidates(FL.prepare(F, v, u)) for x in [crossed(xy, a, b, m['xy'][::2])] if x.any()]



def turn(q):
    """線の向きの変わる幅(°)"""
    d = np.diff(q, axis=0); a = np.unwrap(np.arctan2(d[:, 1], d[:, 0])); return float(np.degrees(a.max() - a.min()))


if __name__ == '__main__':
    HP, SPT, D, MP, WH, OUT = sys.argv[1:7]; ALL = {}; Z, _, _, far = pickle.load(open(MP, 'rb')); H = PR.flags(D).index; P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = np.asarray(K.station_xy(S, N), float); g = lambda k: np.array([P[n][k][~P[n].index.duplicated()].reindex(H).values for n in N], float).T; T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); del P
    V, U = np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd)); _, _, ok, h, c = PC.counted(T, V, U, xy, *PC.net(S, N, xy)); USE = np.flatnonzero([float(S[n][0]) < PC.LAT_MAX for n in N]); MASK = {0: K.make_mask(xy), 1: K.make_mask(xy[USE])}
    Z = Z[Z.ev.isin(far['今'])] if WH == 'A' else Z; I = [H.get_loc(t) for t in Z.t]; org = {k: getattr(FL, k) for k in ('W_LV', 'behind', 'border')}
    for nm in sys.argv[7:] or VAR:
        for k, v in org.items(): setattr(FL, k, VAR[nm].get(k, v))
        ST = VAR[nm].get('st', 0)
        with Pool(4) as p: C = dict(zip(I, p.map(one, I, chunksize=4)))
        full = [[(m[0], m[1]) for m in C[i]] if i in C else [] for i in range(len(H))]; on = np.zeros(len(H), bool); on[I] = [len(C[i]) > 0 for i in I]; sel = {k: m for r in map(PR.pick_run, [(a, full[a:b]) for a, b in PR.runs_of(on)]) for x in r for k, m in x}
        n = Z.n.sum(); cx = sum(C[i][sel[i]][2].sum() for i in sel); an = sum(np.any([m[2] for m in C[i]], 0).sum() for i in I if C[i]); y = Z.assign(f=[C[i][sel[i]][3] if i in sel else np.nan for i in I]).dropna(subset='f'); e = y.groupby('ev')[['n', 'f']].sum(); r = e.f / e.n
        print(nm, '| 選んだ線が横切る', f'{cx / n:.1%}', 'どれかの候補が横切る', f'{an / n:.1%}', '線のある時刻', len(y), '/', len(Z), '20 km超離れた組', f'{y.f.sum() / y.n.sum():.1%}', '半分以上離れる事例', int((r >= .5).sum()), flush=True)
        Q = {i: C[i][sel[i]][1] for i in sel}; ln = np.array([FL.length(q) for q in Q.values()]); tn = np.array([turn(q) for q in Q.values()]); ev = dict(zip(I, Z.ev)); jp = np.array([FL.away(Q[i], Q[i - 1]) for i in Q if i - 1 in Q and ev.get(i) == ev.get(i - 1)])
        print('   長さ', np.percentile(ln, [25, 50, 75]).round(), '50 km未満', f'{(ln < 50).mean():.0%}', '向き180度超', f'{(tn > 180).mean():.1%}', '1時間の離れ', np.median(jp).round(1), '20 km超', f'{(jp > 20).mean():.1%}', flush=True); ALL[nm] = Q
    if OUT: pickle.dump(ALL, open(OUT, 'wb'))
