"""②の広がりを「三角形の網の上でつながっている組だけ」で測る案の試し(2027-01-01、ユーザーの指摘「前線と関係ないところで結んでしまう」)。
数える組は今の②と同じ(5 ℃以上、暖かい側だけに海からの風)。つながり方:
  全部 = 今の②(つながりを問わない) / 三角形 = 5 ℃以上の組だけを、同じ三角形の2辺どうしでつなぐ(境界線がその三角形を通り抜ける)
  風x = 風の境目の組(片方の地点だけに海からの風。南風・東風は別々)で、暖かい側が x ℃以上高いものを三角形でつなぎ、同じつながりに乗る 5 ℃以上の組だけで測る(x = -99 は気温を問わない)
  境n = 風0 のつながりそのものの長さ(一番遠い2組の中点)。そのつながりに 5 ℃以上の組が n 本以上あること
  間y = 5 ℃以上の組の中点が y km 以内なら、つながっているとみなす
前線の近くかの確かめ = ビューアの不連続線(ok=1)から、広がりを決めた2組の中点までの距離
広がり = 1つのつながりの中の、一番遠い2組の中点の距離(つながりのうち最大)。①と同時に6時間以上。
使い方: python3 kanto_pair_chain_test.py <hourly.pkl> <地点.csv> <data> <前の294事例の data> <出力.pkl> <viewer>"""
import sys, pickle, json
import numpy as np, pandas as pd
from scipy.spatial import Delaunay
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import kanto_grid as K, kanto_profile_runs as PR, kanto_profile_events as PE, kanto_pair_span as PS
from kanto_profile_eval import events
from kanto_common import load_stations
HP, SPT, D, D0, OUT = sys.argv[1:6]; P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = np.asarray(K.station_xy(S, N), float); f = PR.flags(D); I = f.index; w = (f.sea_cho | f.sea_tat).values
g = lambda k: np.array([P[n][k][~P[n].index.duplicated()].reindex(I).values for n in N], float).T; T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); del P; V, U = np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd)); A, B = PS.pairs(xy); DS = np.hypot(*(xy[A] - xy[B]).T); v, ok, h, c = PS.warm_sea(T, V, U, A, B, DS)
pid = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(A, B))}; M = (xy[A] + xy[B]) / 2; DM = np.hypot(*(M[:, None] - M[None]).transpose(2, 0, 1)); n = len(A); JT = np.zeros((n, n), bool)
for t in Delaunay(xy).simplices:
    e = [pid.get(tuple(sorted((int(t[a]), int(t[b]))))) for a, b in ((0, 1), (1, 2), (0, 2))]; e = [x for x in e if x is not None]
    for a in e:
        for b in e: JT[a, b] = True


def group(k, J):
    """組 k のつながり(番号)"""
    return connected_components(coo_matrix(J[np.ix_(k, k)]), directed=False)[1]


def chain(k, J):
    l = group(k, J); s = [DM[np.ix_(k[l == i], k[l == i])].max() for i in range(l.max() + 1)]; i = int(np.argmax(s)); return s[i], k[l == i], l.max() + 1


def best(k5, J, base=None):
    """k5 = 数える組、base = つなぐのに使う組(k5 を含む。None なら k5)。戻り値 (広がり, 使った組, かたまりの数)"""
    k = k5 if base is None else base; l = group(k, J); o = (-1, None); L = set(l[np.isin(k, k5)])
    for i in L:
        q = np.intersect1d(k[l == i], k5); s = DM[np.ix_(q, q)].max()
        if s > o[0]: o = (s, q)
    return *o, len(L)


if __name__ == '__main__':
    W = PS.FL.W_LV; EX = (0, -99, 1, 2, 3); GAP = (30, 40, 50); MS = ['全部', '三角形'] + [f'風{x}' for x in EX] + [f'間{y}' for y in GAP] + ['境1', '境2']; R = {m: np.full(len(I), np.nan) for m in MS}; G = {}; dT = T[:, A] - T[:, B]; lim = 5 * np.minimum(DS, 10) / 10
    with np.errstate(invalid='ignore'):
        BD = [(np.where((Z[:, A] >= W) & (Z[:, B] < W), dT, np.where((Z[:, B] >= W) & (Z[:, A] < W), -dT, np.nan))) for Z in (V, -U)]     # 風の境目の組の (暖かい側になるはずの地点 - 反対側) の気温差
    for i in np.flatnonzero(w & ok.any(1)):
        k = np.flatnonzero(ok[i]); R['全部'][i] = DM[np.ix_(k, k)].max(); G[i, '全部'] = (k, 1); s, q, ng = best(k, JT); R['三角形'][i] = s; G[i, '三角形'] = (q, ng)
        for x in EX:
            o = (-1, None, 0)
            for Z in BD:
                b = np.flatnonzero(np.isfinite(Z[i]) & (np.nan_to_num(Z[i], nan=-999) >= (x if x else 1e-9))); k5 = b[(Z[i][b] / np.minimum(DS[b], 10) * 10).round(3) >= 5]
                if len(k5):
                    r = best(k5, JT, b)
                    if r[0] > o[0]: o = r
            if o[1] is not None: R[f'風{x}'][i] = o[0]; G[i, f'風{x}'] = o[1:]
        for nn in (1, 2):
            o = (-1, None)
            for Z in BD:
                b = np.flatnonzero(np.nan_to_num(Z[i], nan=-999) >= 1e-9)
                if not len(b): continue
                hot = (Z[i][b] / np.minimum(DS[b], 10) * 10).round(3) >= 5; l = group(b, JT)
                for u in range(l.max() + 1):
                    if hot[l == u].sum() >= nn: q = b[l == u]; o = max(o, (DM[np.ix_(q, q)].max(), q), key=lambda z: z[0])
            if o[1] is not None: R[f'境{nn}'][i] = o[0]; G[i, f'境{nn}'] = (o[1], 1)
        for y in GAP: s, q, ng = best(k, DM <= y); R[f'間{y}'][i] = s; G[i, f'間{y}'] = (q, ng)
    LN = {}
    from scipy.spatial import cKDTree
    KX, KY = K.KX, K.KY
    for e in json.load(open(f'{sys.argv[6]}/events.json'))['events']:
        for fr in json.load(open(f"{sys.argv[6]}/ev_{e['id']}.json"))['frames']:
            for l in fr['lines']:
                if l['ok'] == 1: LN[pd.Timestamp(fr['t'])] = cKDTree((np.array(l["p"]) - [140, 36]) * [KX, KY])
    def near(m, E):
        d = []
        for a, b in zip(E.start, E.end):
            for i in np.flatnonzero((I >= a) & (I <= b)):
                if (i, m) in G and np.nan_to_num(R[m][i]) >= 50 and I[i] in LN: q = G[i, m][0]; z = np.unravel_index(DM[np.ix_(q, q)].argmax(), (len(q),) * 2); d.append(LN[I[i]].query(M[q[list(z)]] )[0].max())
        return np.array(d)
    rd = lambda d: pd.read_csv(f'{d}/event_exclusions.csv', parse_dates=['start', 'end']); X = rd(D); J = X[X.excluded.isna()]; X0 = rd(D0); J0 = X0[X0.excluded.isna()]; C = J0[J0.label.notna()]; BAD = X0[X0.excluded.isin(['総観規模の前線', '局地前線ではない'])]; TY = pd.read_csv(f'{D}/front_types.csv').set_index('event').type
    ov = lambda a, b, E: bool(((E.start <= b) & (E.end >= a)).any()); syn = lambda a, b: (f.dep[a:b].dropna() >= PE.COLD_H).mean() >= PE.COLD_SHARE and f.turn[a:b].mean() <= -PE.TURN; res = {}
    for m, ss in [('全部', (50,)), ('三角形', (50,))] + [(m, (50,)) for m in MS[2:]] + [('風0', (40, 60))]:
        for s in ss:
            E = events(w & (np.nan_to_num(R[m], nan=-1) >= s), I, 6); y = np.array([syn(a, b) for a, b in zip(E.start, E.end)], bool); z = [ov(a, b, E) for a, b in zip(J.start, J.end)]; res[m, s] = E
            print(f'{m} {s} km: 事例 {len(E)}(総観の形を除くと {(~y).sum()}) 今の211 {sum(z)} 前の294 {sum(ov(a, b, E) for a, b in zip(J0.start, J0.end))} 確認済み57 {sum(ov(a, b, E) for a, b in zip(C.start, C.end))} 総観・違うと判定20 {sum(ov(a, b, E) for a, b in zip(BAD.start, BAD.end))} 型 {TY.reindex(J.event[z]).value_counts().to_dict()}' + (lambda d: f' 両端が線から20 km以内 {(d <= 20).mean():.0%} 最大の離れの中央値 {np.median(d):.0f} km' if len(d) else '')(near(m, E)), flush=True)
    pickle.dump(dict(I=I, N=N, xy=xy, A=A, B=B, h=h, c=c, ok=ok, v=v, R=R, G=G, res=res, T=T), open(OUT, 'wb'))
    in_ = np.zeros(len(I), bool)
    for a, b in zip(J.start, J.end): in_ |= (I >= a) & (I <= b)
    t = np.flatnonzero(in_ & (np.nan_to_num(R['全部']) >= 50)); ng = np.array([G[i, '三角形'][1] for i in t]); print('今の211事例で条件を満たす時刻', len(t), ' つながりが1つ', (ng == 1).sum(), '2つ', (ng == 2).sum(), '3つ以上', (ng > 2).sum(), ' つながりだけでも50 km以上', (R['三角形'][t] >= 50).sum(), ' 中央値 全部→三角形', np.nanmedian(R['全部'][t]).round(), np.nanmedian(R['三角形'][t]).round())
