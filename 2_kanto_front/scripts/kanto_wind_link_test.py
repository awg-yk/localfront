"""条件②のつなぎ方の試し その2(2027-01-01、ユーザー「先行研究の15事例のうち、今まで通り12事例は拾ってほしい」)。
長さは、どれも「数える組(5 ℃以上、暖かい側だけに海からの風)のうち、つながっている中で一番遠い2組の真ん中どうし」。つなぎ方だけを変える:
  共 = 同じ地点を使う数える組だけ(今)/ 近y = 数える組の真ん中どうしが y km 以内 / 全 = つながりを問わない(211事例のときの測り方)
  境x = 温度差が x ℃以上(0 = 暖かい側が少しでも暖かければよい)で、暖かい側だけに海からの風がある隣どうしの組(5 ℃以上も含む)を、同じ地点でたどる
  境x+近40 = 境x に加えて、数える組の真ん中どうしが40 km 以内でもつながる
判定: 長さ50 km 以上が ① 海からの風6時間以上の期間に 1時間以上 / 3時間以上、または ①②が同時に6時間以上
論文の15事例は、そのころにある地点だけで計算する(kanto_paper_now.py と同じ)。上空の風による除外は使わない
使い方: python3 kanto_wind_link_test.py <hourly.pkl> <地点.csv> <data> <前の294事例の data> <線の候補 C.pkl> <出力.pkl>"""
import sys, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import kanto_grid as K, kanto_profile_runs as PR, kanto_profile_events as PE, kanto_pair_span as PS, kanto_strong_lines as SL
from kanto_profile_eval import events, truth, hit
from kanto_common import load_stations
HP, SPT, D, D0, CP, OUT = sys.argv[1:7]; RULES = ['共', '全', '近40', '近50', '近70', '境0', '境1', '境2', '境3', '境0+近40', '境2+近40', '境3+近40']; C = W = None


class Net:
    def __init__(s, T, ws, wd, xy):
        r = np.radians(wd); s.V, s.U = np.where(ws == 0, 0, -ws * np.cos(r)), np.where(ws == 0, 0, -ws * np.sin(r)); s.T, s.xy = T, xy; A, B = s.A, s.B = PS.pairs(xy); DS = np.hypot(*(xy[A] - xy[B]).T); s.v, s.ok, h, c = PS.warm_sea(T, s.V, s.U, A, B, DS); q = np.arange(len(T))[:, None]
        s.dT = np.abs(T[:, A] - T[:, B]); w = 1
        with np.errstate(invalid='ignore'): s.bd = (s.dT > 0) & (((s.V[q, h] >= w) & (s.V[q, c] < w)) | ((-s.U[q, h] >= w) & (-s.U[q, c] < w)))
        M = s.M = (xy[A] + xy[B]) / 2; s.DM = np.hypot(*(M[:, None] - M[None]).transpose(2, 0, 1)); s.JS = (A[:, None] == A) | (A[:, None] == B) | (B[:, None] == A) | (B[:, None] == B)

    def rule(s, i, m):
        k = np.flatnonzero(s.ok[i])
        if not len(k): return np.nan, k
        if m == '全': return s.DM[np.ix_(k, k)].max(), k
        b, J = k, s.JS
        for p in m.split('+'):
            if p[0] == '境': b = np.flatnonzero(s.ok[i] | (s.bd[i] & (s.dT[i] >= float(p[1:]))))
            if p[0] == '近': J = J | (s.ok[i][:, None] & s.ok[i][None] & (s.DM <= float(p[1:])))
        l = connected_components(coo_matrix(J[np.ix_(b, b)]), directed=False)[1]; o = (-1, k)
        for u in np.unique(l[np.isin(b, k)]):
            q = np.intersect1d(b[l == u], k); z = s.DM[np.ix_(q, q)].max(); o = (z, q) if z > o[0] else o
        return o


def hour(i):
    L = max(C[i], key=lambda z: z['w']) if C[i] else None; o = []
    if L is not None: q = np.asarray(L['q'], float); tr = cKDTree(q); m = dict(xy=q, wn=np.c_[-np.diff(q[:, 1]), np.diff(q[:, 0])])
    for r in RULES:
        s, q5 = W.rule(i, r); o.append((s, *((np.nan,) * 3 if L is None or not len(q5) else ((SL.sides(W.xy, W.A[q5], W.B[q5], m) != 0).any(), (tr.query(W.M[q5])[0] <= 20).all(), (tr.query(W.M[q5])[0] <= 20).mean()))))
    return o


def main():
    global C, W
    P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); ALL = [n for n in S if n in P]; P = {n: P[n][~P[n].index.duplicated()] for n in ALL}; f = PR.flags(D); I = f.index; w = f.sea_cho | f.sea_tat
    net = lambda N, h: Net(*[np.array([P[n][k].reindex(h).values for n in N], float).T for k in ('temp', 'ws', 'wd')], np.asarray(K.station_xy(S, N), float))
    # 論文
    PC = pd.read_csv(f'{D}/paper_cases.csv'); ts = lambda s: pd.Timestamp(s.replace('時', ':00')); PC['a'] = [ts(p.split('〜')[0]) for p in PC.期間]; PC['b'] = [ts(f"{p[:4]}-{p.split('〜')[1]}") for p in PC.期間]; PAP = {}
    uv = lambda x: ((-x.ws * np.sin(np.radians(x.wd))).where(x.ws != 0, 0), (-x.ws * np.cos(np.radians(x.wd))).where(x.ws != 0, 0))
    def judge(sea, sp): on = PS.met(sea, sp); e = PS.clusters(on); return {'1h': e, '3h': e[e.n >= 3], '同時6h': events((sea & (sp >= PS.SPAN)).values, sea.index, 6)}
    for r in PC.itertuples():
        h = pd.date_range(r.a - pd.Timedelta('36h'), r.b + pd.Timedelta('36h'), freq='h'); N = [n for n in ALL if P[n][['temp', 'ws']].reindex(h).notna().all(axis=1).mean() > .5]; X = pd.DataFrame({f'{k}_{q}': v for k, s in (('cho', '銚子'), ('tat', '館山')) for y in [P[s].reindex(h)] for q, v in zip(('ws', 'u', 'v'), (y.ws, *(z.round(2) for z in uv(y))))}); sea = (PR.sea_wind(X, 'cho') | PR.sea_wind(X, 'tat')).astype(bool); Z = net(N, h)
        for m in RULES:
            sp = pd.Series([Z.rule(i, m)[0] for i in range(len(h))], h)
            for k, e in judge(sea, sp).items(): PAP[m, k, r.Index] = bool(((e.start <= r.b) & (e.end >= r.a)).any())
    real = (PC.種類 != '局地前線なし').values; W = net(ALL, I); del P; C = pickle.load(open(CP, 'rb')); t = np.flatnonzero(w.values & W.ok.any(1))
    with Pool(4) as p: O = np.array(p.map(hour, t, chunksize=100), float)
    rd = lambda d: pd.read_csv(f'{d}/event_exclusions.csv', parse_dates=['start', 'end']); X0 = rd(D0); J0 = X0[X0.excluded.isna()]; X = rd(D); TR = truth(D); SETS = {'今167': X[X.excluded.isna()], '前294': J0, '確認57': J0[J0.label.notna()], '総観違う20': X0[X0.excluded.isin(['総観規模の前線', '局地前線ではない'])], '日:違う': TR['日:違う'], '違う10': TR['違う10']}
    syn = lambda a, b: (f.dep[a:b].dropna() >= PE.COLD_H).mean() >= PE.COLD_SHARE and f.turn[a:b].mean() <= -PE.TURN; out, EV, R = [], {}, {}
    for a, m in enumerate(RULES):
        R[m] = pd.Series(np.nan, I); R[m].iloc[t] = O[:, a, 0]; q = pd.DataFrame(O[:, a], I[t], ['s', 'x', 'all', 'mean']); q = q[q.s >= 50]
        for k, E in judge(w, R[m]).items():
            E = E[[not syn(a, b) for a, b in zip(E.start, E.end)]]; EV[m, k] = E; z = [q[e.start:e.end] for e in E.itertuples()]; pa = np.array([PAP[m, k, i] for i in range(len(PC))])
            out.append(dict(つなぎ=m, 時間=k, 事例=len(E), 論文15=int(pa[real].sum()), 前線なしを拾う=int(pa[~real].sum()), **{n: hit(E, x) for n, x in SETS.items()}, 線をはさむ=round(q.x.mean(), 2), 全部20km内=round(q['all'].mean(), 2), 線から離れた事例=sum(y['mean'].mean() < .5 for y in z), 拾えない論文=' '.join(f'{PC.a[i]:%y/%m/%d}' for i in np.flatnonzero(real & ~pa))))
    pd.set_option('display.width', 330); pd.set_option('display.max_columns', 40); pd.set_option('display.max_colwidth', 90); pd.set_option('display.unicode.east_asian_width', True); print(pd.DataFrame(out).sort_values(['時間', '事例']).to_string()); pickle.dump(dict(R=R, EV=EV, PAP=PAP), open(OUT, 'wb'))


if __name__ == '__main__': main()
