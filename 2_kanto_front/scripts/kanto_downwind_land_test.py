"""暖かい側の風が「海から陸へ」吹いているか(風下に陸があるか)を条件に足したときの数(2027-01-02、ユーザーの指摘「銚子だと海から海なので該当しない」)。
風下 = 地点から、風の吹いていく向き(16方位)へ、L km までの直線。その 3 km より先に陸(国土地理院の標高タイルで海でない所)があれば「陸へ」とする
使い方: python3 kanto_downwind_land_test.py <hourly.pkl> <地点.csv> <data> <viewer> <CADの期間.json> <標高タイルのフォルダ>"""
import sys
DEM = sys.argv.pop(6)
from kanto_shear_rule_test import *
from kanto_dem import load_dem
NM = '北 北北東 北東 東北東 東 東南東 南東 南南東 南 南南西 南西 西南西 西 西北西 北西 北北西'.split()
E_, SEA_, PX, PY = load_dem(VW, DEM); St = load_stations(SPT) if 'SPT' in globals() else load_stations(sys.argv[2])


def land(n, L):
    """地点 n で、風向 k(16方位)の風の風下 3〜L km に陸があるか"""
    la, lo = map(float, St[n][:2]); o = []
    for k in range(16):
        a = np.radians(k * 22.5 + 180); s = np.arange(3, L + .1, 1); x, y = PX(lo + s * np.sin(a) / (111.2 * np.cos(np.radians(la)))), PY(la + s * np.cos(a) / 111.2); i, j = np.round(y).astype(int), np.round(x).astype(int); ins = (i >= 0) & (j >= 0) & (i < SEA_.shape[0]) & (j < SEA_.shape[1])
        o.append(bool((~SEA_[i[ins], j[ins]]).any()) or bool(((~ins) & ((j < 0) | (i < 0))).any()))
    return np.array(o)


def mask(names, wd, h, L):
    """(時刻, 組)。暖かい側の地点の風下に陸があるか。風向のない時刻は False"""
    T_ = np.array([land(n, L) for n in names]); d = wd[np.arange(len(wd))[:, None], h]; k = np.where(np.isfinite(d), np.round(np.nan_to_num(d) / 22.5).astype(int) % 16, -1); return np.where(k >= 0, T_[h, k], False)


if __name__ == '__main__':
    for L in (30, 50, 100): print(f'風下{L} km に陸がない、海からの風の向き', {n: [NM[k] for k in range(1, 12) if not z[k]] for n in ALL if float(St[n][0]) < 36.5 and not (z := land(n, L))[1:12].all()})
    f = PR.flags(D); I = f.index; w = (f.sea_cho | f.sea_tat).astype(bool); Q = field(ALL, I); i = np.arange(len(I))[:, None]; WD = np.array([P[n].wd.reindex(I).values for n in ALL], float).T; DF = np.abs((WD[i, Q['h']] - WD[i, Q['c']] + 180) % 360 - 180); M = {L: mask(ALL, WD, Q['h'], L) for L in (30, 50, 100)}
    X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); k = X[X.excluded.isna()]; C30 = json.load(open(CJ)); ov = lambda G, a, b: bool(((G.start <= pd.Timestamp(b)) & (G.end >= pd.Timestamp(a))).any()); ts = lambda s: pd.Timestamp(s.replace('時', ':00')); pos = {t: j for j, t in enumerate(I)}
    PAP = []
    for r in pd.read_csv(f'{D}/paper_cases.csv').itertuples():
        a, b = ts(r.期間.split('〜')[0]), ts(f"{r.期間[:4]}-{r.期間.split('〜')[1]}"); t = pd.date_range(a - pd.Timedelta('36h'), b + pd.Timedelta('36h'), freq='h'); uv = lambda x: ((-x.ws * np.sin(np.radians(x.wd))).where(x.ws != 0, 0), (-x.ws * np.cos(np.radians(x.wd))).where(x.ws != 0, 0))
        Y = pd.DataFrame({f'{c}_{q}': v for c, s in (('cho', '銚子'), ('tat', '館山')) for y in [P[s].reindex(t)] for q, v in zip(('ws', 'u', 'v'), (y.ws, *(z.round(2) for z in uv(y))))}); N = [q for q in ALL if P[q][['temp', 'ws']].reindex(t).notna().all(axis=1).mean() > .5]; wq = np.array([P[n].wd.reindex(t).values for n in N], float).T; q = field(N, t); PAP.append((r, a, b, t, (PR.sea_wind(Y, 'cho') | PR.sea_wind(Y, 'tat')).astype(bool), q, {L: mask(N, wq, q['h'], L) for L in M}))
    print('5 ℃以上で暖かい側に海からの風がある、今数える組のうち風下に陸がない割合', {L: round(1 - M[L][okx(Q, DF, '今') & w.values[:, None]].mean(), 3) for L in M})
    for x, L in (('今', None), ('今', 50), ('差', None), ('差', 30), ('差', 50), ('差', 100)):
        o = okx(Q, DF, x) & (M[L] if L else True); mm = PC.met(w, pd.Series(o.sum(1), I)); E = PE.detect(mm).drop(columns='n', errors='ignore'); E['ty'] = '南東'; ct = PE.cold_types(D, f, E); G = E[~((ct.ctype == 2).values & ~np.asarray(PE.confirmed(D, E), bool))]; y = k[[ov(G, a, b) for a, b in zip(k.start, k.end)]]
        hit = [(r.種類, ov(y_, a, b) if len(y_ := PC.clusters(PC.met(s, pd.Series((okx(q, None, x) & (ml[L] if L else True)).sum(1), t)))) else False) for r, a, b, t, s, q, ml in PAP]; t6 = pos[pd.Timestamp('2013-12-06 06:00')]; t1 = pos[pd.Timestamp('2009-11-04 19:00')]; nm = lambda t: [f"{ALL[Q['h'][t, j]]}-{ALL[Q['c'][t, j]]}" for j in np.flatnonzero(o[t])]
        print({'今': '反対向きだけ', '差': '同じ向きも'}[x], f'風下{L} km に陸' if L else '風下は問わない', '| ①②', len(E), '除いた後', len(G), '今の317', len(y), '確認52', int(y.label.notna().sum()), 'CAD30', sum(ov(G, a, b) for a, b in C30), '論文', sum(h for s, h in hit if s != '局地前線なし'), [h for s, h in hit if s == '局地前線なし'], '| 2013-12-06 06時', nm(t6), '羽田-府中', '羽田-府中' in nm(t1), flush=True)
