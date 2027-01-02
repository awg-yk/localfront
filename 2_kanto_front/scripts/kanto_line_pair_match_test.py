"""①② で数えた組(観測)と、不連続線(補間した格子から引く)の食い違いの原因を調べる(2027-01-02、ユーザーの指摘「①②の条件と、不連続線の引き方が整合がとれていないのでこうなってしまう」)。
時刻ごとに、数えた組のうち (1) 選んだ線が横切る組、(2) 選ばなかった候補の線なら横切る組、(3) どの候補も横切らない組 に分ける。次に、候補は今のまま、選び方だけ「数えた組を一番多く横切る線(同数なら温度傾度の合計)」に変えて比べる(続く時刻の離れ20 km以内は同じ)
使い方: python3 kanto_line_pair_match_test.py <hourly.pkl> <地点.csv> <data> <候補.pkl> <出力.pkl>"""
import sys, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_front_line as FL, kanto_pair_count as PC, kanto_profile_runs as PR
from kanto_common import load_stations


def crossed(xy, A, B, q):
    """組(A, B)を結ぶ線分が線 q と奇数回交わるか(= 両端が線の反対側にある)"""
    c = lambda o, u, v: (u[..., 0] - o[..., 0]) * (v[..., 1] - o[..., 1]) - (u[..., 1] - o[..., 1]) * (v[..., 0] - o[..., 0]); a, b, u, v = xy[A][:, None], xy[B][:, None], q[None, :-1].astype(float), q[None, 1:].astype(float); return ((c(u, v, a) * c(u, v, b) < 0) & (c(a, b, u) * c(a, b, v) < 0)).sum(1) % 2 == 1


if __name__ == '__main__':
    HP, SPT, D, CP, OUT = sys.argv[1:6]; f = PR.flags(D); H = f.index; X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); X = X[X.excluded.isna()]
    P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = np.asarray(K.station_xy(S, N), float); g = lambda k: np.array([P[n][k][~P[n].index.duplicated()].reindex(H).values for n in N], float).T; T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); del P
    V, U = np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd)); _, _, ok, h, c = PC.counted(T, V, U, xy, *PC.net(S, N, xy)); met = PC.met(f.sea_cho | f.sea_tat, pd.Series(ok.sum(1), H)).values; ev = np.zeros(len(H), int)
    for r in X.itertuples(): ev[(H >= r.start) & (H <= r.end)] = r.event
    on = met & (ev > 0); C = pickle.load(open(CP, 'rb')); R = pd.read_csv(f'{D}/profile_runs.csv.gz', parse_dates=['t']).drop_duplicates('t').set_index('t'); Q = [[] for _ in H]; rows = []; cur = {}
    for i in np.flatnonzero(on):
        j = np.flatnonzero(ok[i]); a, b = h[i, j], c[i, j]; M = []
        for m, z in enumerate(C[i]): M.append(crossed(xy, a, b, z['q'])); z['w2'] = M[-1].sum() + z['w'] / 1e5
        Q[i] = [(z['w2'], z['q']) for z in C[i]]; t = H[i]; k = -1
        if t in R.index and len(C[i]): d = [abs(z['lat'] - R.lat[t]) + abs(z['lon'] - R.lon[t]) + abs(z['c'] - R.c[t]) for z in C[i]]; k = int(np.argmin(d)); assert min(d) < .01, (t, min(d))
        cur[i] = k; any_ = np.any(M, 0) if M else np.zeros(len(j), bool); cr = M[k] if k >= 0 else np.zeros(len(j), bool); rows.append((ev[i], t, len(j), len(C[i]), cr.sum(), max([x.sum() for x in M], default=0), (any_ & ~cr).sum(), (~any_).sum()))
    Z = pd.DataFrame(rows, columns='ev t n cand cur best other none'.split())
    with Pool(4) as p: ch = [x for r in p.imap(PR.pick_run, [(a, [Q[i] if on[i] else [] for i in range(a, b)]) for a, b in PR.runs_of(on & np.array([len(q) > 0 for q in Q]))], chunksize=4) for x in r]
    new = {k: m for x in ch for k, m in x}; mid = (xy[h] + xy[c]) / 2 if h.ndim == 1 else None; far = {}
    for nm, s in (('今', cur), ('組を多く横切る', new)):
        fr, cx, L, G, jp = [], [], [], [], []; prev = None
        for i in Z.index:
            k_ = H.get_loc(Z.t[i]); m = s.get(k_, -1); j = np.flatnonzero(ok[k_]); q = C[k_][m]['q'] if m >= 0 else None
            fr.append((cKDTree(q).query((xy[h[k_, j]] + xy[c[k_, j]]) / 2)[0] > 20).sum() if q is not None else np.nan); cx.append((crossed(xy, h[k_, j], c[k_, j], q)).sum() if q is not None else np.nan); L.append(C[k_][m]['len'] if m >= 0 else np.nan); G.append(C[k_][m]['G'] if m >= 0 else np.nan)
            jp.append(FL.away(q, prev[1]) if prev and q is not None and prev[1] is not None and prev[0] == k_ - 1 and ev[k_] == ev[k_ - 1] else np.nan); prev = (k_, q)
        Z[nm + 'far'], Z[nm + 'cx'] = fr, cx; y = Z[Z[nm + 'far'].notna()]; e = y.groupby('ev')[['n', nm + 'far']].sum(); r = e[nm + 'far'] / e.n; far[nm] = r.index[r >= .5].tolist(); jp = np.array(jp)
        print(nm, '線のある時刻', len(y), '/', len(Z), '横切る組', f"{y[nm + 'cx'].sum() / y.n.sum():.1%}", '20 km超離れた組', f"{y[nm + 'far'].sum() / y.n.sum():.1%}", '長さの中央値', np.nanmedian(L).round(), '温度傾度', np.nanmedian(G).round(1), '1時間の離れ 中央値', np.nanmedian(jp).round(1), '20 km超', int((jp > 20).sum()), '半分以上離れる事例', len(far[nm]), far[nm])
    for nm, y in (('313事例', Z), ('A の事例', Z[Z.ev.isin(far['今'])])): s = y[['cur', 'other', 'none']].sum(); print(nm, '組', y.n.sum(), (s / y.n.sum()).round(3).to_dict(), '一番多く横切る候補', f'{y.best.sum() / y.n.sum():.1%}', '線が変わる時刻', f"{np.mean([cur[H.get_loc(t)] != new.get(H.get_loc(t), -1) for t in y.t]):.0%}")
    pickle.dump((Z, cur, new, far), open(OUT, 'wb'))
