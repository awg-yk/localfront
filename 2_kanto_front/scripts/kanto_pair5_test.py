"""温度傾度 上位20%(13.0 ℃/100 km)の代わりに「前線をはさむ近隣のアメダス2地点の気温差が X ℃以上」を使うと、事例がどう変わるか(試し、2026-12-27、ユーザーの案)。検出の条件は変えていない。
近隣の2地点 = NB km 以内の組。線をはさむ = 2地点を結ぶ線分が、線と交わるもの(sides。2026-12-28 から。以前は、一番近い線の点から見て両側にあり、どちらも線の端より外でないもの。銚子など線の端の先にある地点を使えなかった)。気温差 = 暖気側 − 寒気側(観測値、補間・標高の補正なし)。℃/10 km は、2地点の直線距離で割った値。案① = 10 km より近い組だけ10 km あたりに直し、10 km 以上の組は℃のまま(ユーザーの案)
線は2通り: G0 = 前線形成関数 ≥ 1 だけ(温度傾度の下限なし。気温差の条件に置き換える) / G13 = 今の線(温度傾度も満たす。気温差の条件を足す)
ほかの条件は今と同じ: 海からの風 5 m/s、50 km、型の向き、6時間(1時間の途切れは可)、総観規模の前線の形を外す。人の判断で外す前の数
使い方: python3 kanto_pair5_test.py <hourly.pkl> <地点.csv> <data> <出力.csv> [組の作り方 NB = km の数、既定20 / D = 隣どうし]"""
import sys, pickle
from multiprocessing import Pool
from scipy.spatial import Delaunay
import numpy as np, pandas as pd
import kanto_grid as K, kanto_front_line as FL, kanto_profile_runs as PR, kanto_profile_events as PE
from kanto_profile_eval import truth, hit, events
from kanto_common import load_stations
NB = sys.argv[5] if len(sys.argv) > 5 else '20'; DMAX = 40   # D(隣どうし)のとき、これより長い線は使わない(山や海を大きくまたぐ外周の線)


def pairs(xy):
    """組にするか(np.triu_indices の順)。NB が数 = その km 以内、D = 隣どうし(ドロネー三角形分割の辺で DMAX km 以内)"""
    A, B = np.triu_indices(len(xy), 1); d = np.hypot(*(xy[A] - xy[B]).T)
    if NB != 'D': return d <= float(NB)
    E = {tuple(sorted((int(t[a]), int(t[b])))) for t in Delaunay(xy).simplices for a, b in ((0, 1), (1, 2), (0, 2))}; return (d <= DMAX) & np.array([(int(a), int(b)) in E for a, b in zip(A, B)])


def sides(xy, A, B, m):
    """組(A, B)を結ぶ線分が線 m と交わるか。0 = 交わらない(2回交わる = 同じ側にある、も含む)、+1 = A が暖気側、-1 = B が暖気側"""
    c = lambda o, u, v: (u[..., 0] - o[..., 0]) * (v[..., 1] - o[..., 1]) - (u[..., 1] - o[..., 1]) * (v[..., 0] - o[..., 0]); a, b, q, r = xy[A][:, None], xy[B][:, None], m['xy'][None, :-1], m['xy'][None, 1:]
    x = (c(q, r, a) * c(q, r, b) < 0) & (c(a, b, q) * c(a, b, r) < 0); return np.where(x.sum(1) % 2 == 1, np.sign(((xy[A] - xy[B]) * m['wn'][x.argmax(1)]).sum(1)), 0)


def one(i):
    F, V, U = (K.interp(xy, z[i], mask) for z in (T, Vs, Us)); o = []
    for m in FL.lines(F, V, U, [0.0, G13], 50):
        dT = (T[i][A] - T[i][B]) * (s := sides(xy, A, B, m)); k = (s != 0) & np.isfinite(dT); x = np.sort(dT[k].round(3))[::-1]; y = (dT / DS * 10)[k]; c = (dT / np.minimum(DS, 10) * 10)[k].round(3)
        o.append((H[i], m['k'], m['len'], m['G'], m['dv'], m['de'], m['lat'], m['lon'], int(k.sum()), *[x[r] if len(x) > r else np.nan for r in (0, 1, 2)], np.median(x) if len(x) else np.nan, y.max() if len(y) else np.nan, np.median(y) if len(y) else np.nan, c.max() if len(c) else np.nan))
    return o


def det(R):
    on = w & np.asarray(I.isin(R.t)); E = events(on, I, 6); q = R.sort_values('len').groupby('t')[['dv', 'de']].last().reindex(I); g = (f.dep >= PE.COLD_H).astype(float).where(f.dep.notna()); k = [not (g[a:b].mean() >= PE.COLD_SHARE and not q.de[a:b].median() > q.dv[a:b].median() and f.turn[a:b].mean() <= -PE.TURN) for a, b in zip(E.start, E.end)]; return E[np.array(k, bool)].reset_index(drop=True)


if __name__ == '__main__':
    HP, SPT, D, OUT = sys.argv[1:5]; f = PR.flags(D); I = f.index; w = (f.sea_cho | f.sea_tat).values; H = I[w]; P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = K.station_xy(S, N); mask = K.make_mask(xy); g = lambda k: np.array([P[n][k][~P[n].index.duplicated()].reindex(H).values for n in N]).T; T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); del P; Vs, Us = np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd)); G13 = PR.threshold(D)
    A, B = np.triu_indices(len(N), 1); k = pairs(xy); A, B = A[k], B[k]; DS = np.hypot(*(xy[A] - xy[B]).T); print(f'組の作り方 {NB}: 組 {len(A)}、距離の中央値 {np.median(np.hypot(*(xy[A] - xy[B]).T)):.0f} km、組のない地点 {len(N) - len(set(A) | set(B))}、海からの風のある時刻 {len(H)}', flush=True)
    with Pool(4) as p: R = pd.DataFrame(sum(p.map(one, range(len(H)), chunksize=100), []), columns='t k len G dv de lat lon pairs d1 d2 d3 dm r1 rm c1'.split())
    R.to_csv(OUT, index=False); X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); X = X[X.event <= 300]; J = pd.read_csv(f'{D}/events_275_judged.csv', parse_dates=['start', 'end']); l = J.label.fillna(''); good = J[J.excluded.isna() & l.str.contains('局地前線に見える|^局地前線\\(|^局地前線だけ|^CAD|暖域内の局地前線\\(|による局地前線|影響を受けた局地前線')]; TR = truth(D); ov = lambda E, q: np.array([bool(((q.start <= b) & (q.end >= a)).any()) for a, b in zip(E.start, E.end)], bool); O = []
    def row(n, r):
        E = det(r); h = (E.end - E.start) / pd.Timedelta('1h') + 1; q = r.groupby('t').lat.median().reindex(I); O.append(dict(条件=n, 事例=len(E), 今の300が残る=int(ov(X, E).sum()), 新しい=int((~ov(E, X)).sum()), 確認済み=f'{hit(E, good)}/{len(good)}', 違う10=hit(E, TR['違う10']), 日違う7=hit(E, TR['日:違う']), 総観15=hit(E, TR['総観15']), CAD85=hit(E, TR['CAD85']), CADよい5=hit(E, TR['CADよい5']), 時間=h.median(), 緯度=round(np.nanmedian([q[a:b].median() for a, b in zip(E.start, E.end)]), 2)))
    G0, G1 = R[R.k == 0], R[R.k == 1]; row('今(上位20%)', G1); row('下限なし', G0)
    for c, n in (('d1', '1組'), ('d2', '2組'), ('d3', '3組')):
        for v in (3, 4, 5): row(f'置き換え {n}が{v}℃以上', G0[G0[c] >= v])
    for v in (1.3, 2, 3, 4, 5): row(f'置き換え 1組が{v}℃/10 km以上', G0[G0.r1 >= v])
    for v in (3, 4, 5): row(f'置き換え 案① {v}以上', G0[G0.c1 >= v])
    for v in (4, 5): row(f'今の線に足す 1組が{v}℃以上', G1[G1.d1 >= v])
    pd.options.display.width = 300; pd.options.display.max_columns = 40; print(pd.DataFrame(O).to_string(index=False)); z = G1; print('今の線: はさむ組の数 中央値', z.pairs.median(), ' 0組の線', round((z.pairs == 0).mean(), 3), ' 1組以上5℃', round((z.d1 >= 5).mean(), 2)); y = G0[G0.d1 >= 5]; print('5℃以上の線の温度傾度 [℃/100 km] 5,25,50%', y.G.quantile([.05, .25, .5]).round(1).tolist(), ' 13未満', round((y.G < 13).mean(), 3))
    e = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); e = e[(e.event <= 300) & e.excluded.isna()]; m = z.groupby('t')[['d1', 'dm', 'r1', 'rm']].max(); q = pd.DataFrame([m[a:b].median() for a, b in zip(e.start, e.end)]); print('今の事例の毎時の値の中央値の、事例の中央値: 組の最大 ', q.median().round(2).to_dict(), len(e))
    nl = ~np.isin(H, G1.t.unique()); q = np.abs(T[nl][:, A] - T[nl][:, B]); print('今の線がない時刻', int(nl.sum()), ' 組の気温差が5℃以上の割合 [%]、距離ごと', {f'{a}〜{b} km': (int(((DS >= a) & (DS < b)).sum()), round(float(np.nanmean(q[:, (DS >= a) & (DS < b)] >= 5) * 100), 1)) for a, b in ((0, 15), (15, 20), (20, 25), (25, 30), (30, 41)) if ((DS >= a) & (DS < b)).any()})
