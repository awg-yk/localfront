"""すれ違いの決まり(反対向きの成分を求める)を少しゆるめたときの数(2027-01-02、ユーザーの質問。2009-11-04 19時の羽田(南西6.2)–府中(西北西1.0)は、冷たい側の横の成分が +0.1 m/s のために数えない)
使い方: python3 kanto_shear_rule_test.py <hourly.pkl> <地点.csv> <data> <viewer> <CADの期間.json>"""
import sys, json
import kanto_zero_wind_test as Z
from kanto_zero_wind_test import *
NM = '北 北北東 北東 東北東 東 東南東 南東 南南東 南 南南西 南西 西南西 西 西北西 北西 北北西'.split()


def okx(q, df, x):
    """今 = 条件②(2027-01-02)。差 = すれ違いを、反対向きでなくても、横の成分の差が低気圧性なら数える。16方位 = 冷たい側の風向が記録の刻み(16方位、±11.25度)の中で反対向きになりうれば数える。45・67.5 = 差が低気圧性で、風向が x 度以上違えば(静穏は問わず)数える"""
    e = 1e-9; w1 = q['v'] & ((q['v1'] >= e) | (q['e1'] >= e)); hit = q['hn'] - q['cn'] >= e; R_ = np.radians(11.25); cyc = (q['hp'] >= e) & (q['hp'] - q['cp'] >= e)
    return w1 & (hit | (q['hp'] >= e) & (q['cp'] < e) | (cyc if x == '差' else (q['hp'] >= e) & (q['cp'] * np.cos(R_) - np.abs(q['cn']) * np.sin(R_) < e) if x == '16方位' else cyc & ~(df < x - .1) if x != '今' else False))


if __name__ == '__main__':
    f = PR.flags(D); I = f.index; w = (f.sea_cho | f.sea_tat).astype(bool); Q = field(ALL, I); i = np.arange(len(I))[:, None]; WS, WD = (np.array([P[n][k].reindex(I).values for n in ALL], float).T for k in ('ws', 'wd')); wc, dc, dh = WS[i, Q['c']], WD[i, Q['c']], WD[i, Q['h']]; now = okx(Q, None, '今')
    DF = np.abs((dh - dc + 180) % 360 - 180); X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); on = np.zeros(len(I), bool)
    for r in X[X.excluded.isna()].itertuples(): on |= (I >= r.start) & (I <= r.end)
    e = 1e-9; z = Q['v'] & on[:, None] & ((Q['v1'] >= e) | (Q['e1'] >= e)) & ~now; c = (Q['hp'] >= e) & (Q['hp'] - Q['cp'] >= e); print('事例の期間で、暖かい側に海からの風があるが食い違わない組', z.sum(), '横の差は低気圧性', (z & c).sum(), 'うち16方位の刻みで変わりうる', (z & okx(Q, DF, '16方位')).sum(), '風向の差45度以上', (z & okx(Q, DF, 45)).sum(), '67.5度以上', (z & okx(Q, DF, 67.5)).sum(), '冷たい側1 m/s以下', (z & c & (wc <= 1)).sum())
    import collections; print(collections.Counter('-'.join((ALL[Q['h'][i_, j_]], ALL[Q['c'][i_, j_]])) for i_, j_ in zip(*np.nonzero(z & c))).most_common(12))
    X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); k = X[X.excluded.isna()]; C30 = json.load(open(CJ)); ov = lambda G, a, b: bool(((G.start <= b) & (G.end >= a)).any()); ts = lambda s: pd.Timestamp(s.replace('時', ':00')); M = json.load(open(f'{VW}/events.json')); nm = [s['n'].split('（')[0] for s in M['st']]; XY = np.array([[s['lon'] * 90, s['lat'] * 111] for s in M['st']])[[nm.index(n.split('（')[0]) for n in ALL]]; pos = {t: i for i, t in enumerate(I)}; LN = {}
    for e in M['events']:
        for z in json.load(open(f"{VW}/ev_{e['id']}.json"))['frames']:
            L = [l for l in z['lines'] if l['ok']]
            if L: LN[pd.Timestamp(z['t'])] = np.array(L[0]['p']) * [90, 111]
    PAP = []
    for r in pd.read_csv(f'{D}/paper_cases.csv').itertuples():
        a, b = ts(r.期間.split('〜')[0]), ts(f"{r.期間[:4]}-{r.期間.split('〜')[1]}"); t = pd.date_range(a - pd.Timedelta('36h'), b + pd.Timedelta('36h'), freq='h'); uv = lambda x: ((-x.ws * np.sin(np.radians(x.wd))).where(x.ws != 0, 0), (-x.ws * np.cos(np.radians(x.wd))).where(x.ws != 0, 0))
        Y = pd.DataFrame({f'{c}_{q}': v for c, s in (('cho', '銚子'), ('tat', '館山')) for y in [P[s].reindex(t)] for q, v in zip(('ws', 'u', 'v'), (y.ws, *(z.round(2) for z in uv(y))))}); N = [q for q in ALL if P[q][['temp', 'ws']].reindex(t).notna().all(axis=1).mean() > .5]; wq = np.array([P[n].wd.where(P[n].ws > 0).reindex(t).values for n in N], float).T; q = field(N, t); PAP.append((r, a, b, t, (PR.sea_wind(Y, 'cho') | PR.sea_wind(Y, 'tat')).astype(bool), q, np.abs((wq[np.arange(len(t))[:, None], q['h']] - wq[np.arange(len(t))[:, None], q['c']] + 180) % 360 - 180)))
    for x in ('今', '差', '16方位', 45, 67.5):
        o = okx(Q, DF, x); mm = PC.met(w, pd.Series(o.sum(1), I)); E = PE.detect(mm).drop(columns='n', errors='ignore'); E['ty'] = '南東'; ct = PE.cold_types(D, f, E); G = E[~((ct.ctype == 2).values & ~np.asarray(PE.confirmed(D, E), bool))]; fa = c = 0; d = np.abs((dh - dc + 180) % 360 - 180)[mm.values > 0][o[mm.values > 0]]
        for t, l in LN.items():
            i_ = pos.get(t)
            if i_ is None or not mm.iloc[i_]: continue
            j = np.flatnonzero(o[i_]); z = cKDTree(l).query((XY[Q['h'][i_, j]] + XY[Q['c'][i_, j]]) / 2)[0]; fa += (z > 20).sum(); c += len(j)
        hit = [(r.種類, ov(pd.DataFrame(y), a, b) if len(y := PC.clusters(PC.met(s, pd.Series(okx(q, z, x).sum(1), t)))) else False) for r, a, b, t, s, q, z in PAP]; y = k[[ov(G, a, b) for a, b in zip(k.start, k.end)]]; t = pos[pd.Timestamp('2013-12-06 06:00')]
        print(x, '| ①②', len(E), '除いた後', len(G), '今の317', len(y), '確認52', int(y.label.notna().sum()), 'CAD30', sum(ov(G, pd.Timestamp(a), pd.Timestamp(b)) for a, b in C30), '論文', sum(h for s, h in hit if s != '局地前線なし'), [h for s, h in hit if s == '局地前線なし'], '20km超', f'{fa / c:.1%}', '風向の差45度以内', f'{(d <= 45.1).mean():.0%}', '2013-12-06 06時', [f"{ALL[Q['h'][t, j]]}-{ALL[Q['c'][t, j]]}" for j in np.flatnonzero(o[t]) if ALL[Q['h'][t, j]] == '銚子'], flush=True)
