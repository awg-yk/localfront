"""線の風の見方を、②と同じ「隣どうしの地点の風」に置き換える案(2027-01-02、ユーザー「②で決めた線が不連続線を引くときにあまり活かされていない」)。
等温線(0.5 ℃おき、10 kmの幅でならした気温)が横切る隣どうしの組について、②と同じ風の条件(暖かい側に海からの風、ぶつかるか低気圧性にすれ違う)を満たすかを見る(気温差は問わない = 風の組)。風の組を続けて横切る所をつなぐ(間が JOIN km 以内)。その中に②で数えた組(5 ℃以上)を1つ以上含むものを候補にする。
補間した風・1 m/s の境・熊谷の決まりは使わない。海の側 = 暖かい側が南寄り(または東寄り)を向く部分だけを使う決まり(今の線の seaward と同じ。U の字の線を防ぐ)。初めに、海の側なし・途切れ20と40 km を比べ(40 km が良い。組の最大の長さ DMAX と同じ)、次に海の側ありを比べた。必ず横切る組(need)は、②の組か、風を問わない5 ℃以上の組(今の線と同じ)かを比べる。選び方は2通り: 傾度 = 温度傾度の合計(今の線と同じ)、組 = ②の組を横切る数。続く時刻の離れは今と同じ20 km以内
使い方: python3 kanto_same_wind_line_test.py <hourly.pkl> <地点.csv> <data> <match_test の出力.pkl> <候補.pkl> <出力.pkl>"""
import sys, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_front_line as FL, kanto_pair_count as PC, kanto_profile_runs as PR, kanto_strong_lines as SL
from kanto_common import load_stations
from kanto_line_pair_match_test import crossed
from kanto_line_pair_cause_test import turn
from kanto_pair_isotherm_test import hits


def one(i):
    """時刻 i の候補 [辞書]。JOIN ごと"""
    F = K.interp(xy, T[i], mask); o = {j: [] for j in JOINS}; w = np.flatnonzero(wi[i]); a, b = h[i, w], c[i, w]; p5 = ok[i, w]
    if np.isnan(F).all() or not ok[i].any(): return o
    S = FL.smooth(F, FL.SIG); f = FL.Field(F, S)
    for t in np.arange(np.ceil(np.nanmin(S) / FL.STEP_T) * FL.STEP_T, np.nanmax(S), FL.STEP_T):
        for q in FL.contour(S, float(t), FL.L_SEG, f):
            k0 = sorted({int(x) for n in np.flatnonzero(crossed(xy, a, b, q)) for x in hits(q, xy[a[n]], xy[b[n]])})
            if len(k0) < 2: continue
            e = q[:, ::-1]; d = np.gradient(q, axis=0); n = np.c_[-d[:, 1], d[:, 0]] / np.hypot(*d.T)[:, None]; n = n * np.sign(np.nansum(n[:, 0] * f.wx(e) + n[:, 1] * f.wy(e)))   # n = 暖かい側
            for key in JOINS:
                J, sea, need = key
                for u0, u1 in [(0, len(q))] if not sea else sorted({z for ty in '南東' for z in FL.spans(FL.bridge(q, FL.seaward(n, ty)))}):
                    k = [x for x in k0 if u0 <= x < u1 - 1]
                    if len(k) < 2: continue
                    for g in np.split(k, np.flatnonzero(np.diff(k) * FL.STEP > J) + 1):
                        u = q[g[0]:g[-1] + 2]; L = FL.length(u)
                        if L < FL.L_SEG: continue
                        x = int(crossed(xy, a[p5], b[p5], u).sum())
                        if not (x if need else crossed(xy, A5[i], B5[i], u).any()): continue
                        G = float(np.nan_to_num(f.G(u[:, ::-1])).mean()); o[key].append(dict(傾度=G * L / 100, 組=x + G * L / 1e7, q=u.astype(np.float32), G=G, len=L, c=float(t)))
    return o


def score(nm, L):
    fr, cx, ln, G, jp, tn = [], [], [], [], [], []; pv = None
    for i, e in zip(I, Z.ev):
        m = L.get(i); j = np.flatnonzero(ok[i])
        if m is None: fr.append(np.nan); pv = None; continue
        q = m['q']; fr.append((cKDTree(q).query((xy[h[i, j]] + xy[c[i, j]]) / 2)[0] > 20).sum()); cx.append(crossed(xy, h[i, j], c[i, j], q).sum()); ln.append(m['len']); G.append(m['G']); tn.append(turn(q[::2]))
        if pv and pv[0] == i - 1 and pv[1] == e: jp.append(FL.away(q, pv[2]))
        pv = (i, e, q)
    y = Z.assign(f=fr).dropna(subset='f'); e = y.groupby('ev')[['n', 'f']].sum(); r = e.f / e.n; jp, ln = np.array(jp), np.array(ln)
    print(nm, '\n   線のある時刻', len(y), '/', len(Z), '横切る組', f'{sum(cx) / Z.n.sum():.1%}', '20 km超離れた組', f'{y.f.sum() / y.n.sum():.1%}', '半分以上離れる事例', int((r >= .5).sum()), '長さ', np.percentile(ln, [25, 50, 75]).round(), '50 km未満', f'{np.mean(ln < 50):.0%}', '温度傾度', np.median(G).round(1), '向き180度超', f'{(np.array(tn) > 180).mean():.1%}', '1時間の離れ', np.median(jp).round(1), '20 km超', f'{(jp > 20).mean():.1%}', flush=True); return r.index[r >= .5].tolist()


if __name__ == '__main__':
    HP, SPT, D, MP, CP, OUT = sys.argv[1:7]; Z, cur, _, far = pickle.load(open(MP, 'rb')); H = PR.flags(D).index; P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = np.asarray(K.station_xy(S, N), float); mask = K.make_mask(xy); g = lambda k: np.array([P[n][k][~P[n].index.duplicated()].reindex(H).values for n in N], float).T; T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); del P
    V, U = np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd)); net = PC.net(S, N, xy); _, _, ok, h, c = PC.counted(T, V, U, xy, *net); t5 = SL.T_MIN; SL.T_MIN = .05; wi = PC.counted(T, V, U, xy, *net)[2]; SL.T_MIN = t5; assert (wi | ~ok).all(); I = [H.get_loc(t) for t in Z.t]; JOINS = ((40, 1, 1), (40, 1, 0)); v5 = PC.counted(T, V, U, xy, *net)[0]; A5, B5 = [net[0][v5[i]] for i in range(len(H))], [net[1][v5[i]] for i in range(len(H))]
    print('1時刻の組 中央値: ②', np.median(ok[I].sum(1)), '風の組', np.median(wi[I].sum(1))); O = pickle.load(open(CP, 'rb')); A_ = {i: dict(O[i][cur[i]]) for i in I if cur[i] >= 0}; del O; score('今の線', A_); ALL = {}
    with Pool(4) as p: R = dict(zip(I, p.map(one, I, chunksize=8)))
    for J in JOINS:
        on = np.zeros(len(H), bool); on[I] = [len(R[i][J]) > 0 for i in I]
        for by in ('傾度', '組'):
            sel = {k: R[k][J][m] for r in map(PR.pick_run, [(a, [[(m[by], m['q']) for m in R[i][J]] if i in R else [] for i in range(a, b)]) for a, b in PR.runs_of(on)]) for x in r for k, m in x}; ALL[J, by] = sel; print('  ', score(f'②と同じ風(途切れ {J[0]} kmまで、海の側 {"あり" if J[1] else "なし"}、必ず横切る = {"②の組" if J[2] else "5 ℃以上の組"}、選び方 {by})', sel)); d = [np.median(cKDTree(sel[i]['q']).query(A_[i]['q'])[0]) for i in I if i in sel and i in A_]; print('   今の線との離れ', np.percentile(d, [25, 50, 75, 90]).round(1))
    pickle.dump((Z, A_, ALL), open(OUT, 'wb'))
