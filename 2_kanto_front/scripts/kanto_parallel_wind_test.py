"""前線に平行な風(北東〜南西にのびる前線で、暖かい側が南西の風)のとき、条件②が冷たい側の風向だけで決まるかの確かめ(2027-01-02、ユーザーの質問)。
あわせて、冷たい側の弱い風(x m/s 未満)を静穏と同じ風0とみなしたときの数。暖かい側はそのまま
使い方: python3 kanto_parallel_wind_test.py <hourly.pkl> <地点.csv> <data> <viewer> <CADの期間.json>"""
import sys, json
import kanto_zero_wind_test as Z
from kanto_zero_wind_test import *
NM = '北 北北東 北東 東北東 東 東南東 南東 南南東 南 南南西 南西 西南西 西 西北西 北西 北北西'.split()


def okx(q, wc, x):
    """冷たい側の風速 wc が x m/s 未満なら風0とする"""
    k = wc < x; p = dict(q); p.update({n: np.where(k, 0, q[n]) for n in('v2', 'e2', 'cn', 'cp')}); return ok(p, 0, 0, 0)


if __name__ == '__main__':
    print('式での確かめ: 北東〜南西の前線(暖かい側が南東)、暖かい側 = 南西の風 5 m/s、冷たい側 2 m/s の16方位')
    n = np.array([-1, 1]) / 2 ** .5; r = np.radians(np.arange(16) * 22.5); u2, v2 = -2 * np.sin(r), -2 * np.cos(r); u1, v1 = 5 / 2 ** .5, 5 / 2 ** .5
    q = dict(v=np.ones(16, bool), v1=np.full(16, v1), v2=v2.round(9), e1=np.full(16, -u1), e2=(-u2).round(9), hn=np.full(16, u1 * n[0] + v1 * n[1]), cn=u2 * n[0] + v2 * n[1], hp=np.full(16, u1 * n[1] - v1 * n[0]), cp=u2 * n[1] - v2 * n[0]); o = ok(q, 0, 0, 0); print(' 数える', [a for a, b in zip(NM, o) if b], ' 数えない', [a for a, b in zip(NM, o) if not b])
    f = PR.flags(D); I = f.index; w = (f.sea_cho | f.sea_tat).astype(bool); Q = field(ALL, I); i = np.arange(len(I))[:, None]; WS, WD = (np.array([P[n][k].reindex(I).values for n in ALL], float).T for k in ('ws', 'wd')); wc, dc, dh = WS[i, Q['c']], WD[i, Q['c']], WD[i, Q['h']]; now = ok(Q, 0, 0, 0)
    m = PC.met(w, pd.Series(now.sum(1), I)).values > 0; xy = np.array(K.station_xy(S, ALL), float); dx = xy[Q['c']] - xy[Q['h']]; az = np.degrees(np.arctan2(dx[..., 0], dx[..., 1])) % 360   # 暖かい側から冷たい側への向き
    g = Q['v'] & w.values[:, None] & (np.abs(az - 315) <= 30) & (np.abs(dh - 225) <= 23)
    for s, z in (('海からの風がある全時刻', g), ('①②を満たす時刻だけ', g & m[:, None])):
        y = now[z]; a, b = wc[z], dc[z]; so = ~y; print(s, '冷たい側が北西寄り・暖かい側が南南西〜西南西の5 ℃以上の組', len(y), '数える', f'{y.mean():.0%}', '| 数えない組の冷たい側: 風速 1 未満', f'{(a[so] < 1).mean():.0%}', '1.6 未満', f'{(a[so] < 1.6).mean():.0%}', '向き', pd.Series([NM[int(round(v / 22.5)) % 16] for v in b[so] if v == v]).value_counts(normalize=True).round(2).head(6).to_dict())
    X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); k = X[X.excluded.isna()]; C30 = json.load(open(CJ)); ov = lambda G, a, b: bool(((G.start <= b) & (G.end >= a)).any()); ts = lambda s: pd.Timestamp(s.replace('時', ':00')); M = json.load(open(f'{VW}/events.json')); nm = [s['n'].split('（')[0] for s in M['st']]; XY = np.array([[s['lon'] * 90, s['lat'] * 111] for s in M['st']])[[nm.index(n.split('（')[0]) for n in ALL]]; pos = {t: i for i, t in enumerate(I)}; LN = {}
    for e in M['events']:
        for z in json.load(open(f"{VW}/ev_{e['id']}.json"))['frames']:
            L = [l for l in z['lines'] if l['ok']]
            if L: LN[pd.Timestamp(z['t'])] = np.array(L[0]['p']) * [90, 111]
    PAP = []
    for r in pd.read_csv(f'{D}/paper_cases.csv').itertuples():
        a, b = ts(r.期間.split('〜')[0]), ts(f"{r.期間[:4]}-{r.期間.split('〜')[1]}"); t = pd.date_range(a - pd.Timedelta('36h'), b + pd.Timedelta('36h'), freq='h'); uv = lambda x: ((-x.ws * np.sin(np.radians(x.wd))).where(x.ws != 0, 0), (-x.ws * np.cos(np.radians(x.wd))).where(x.ws != 0, 0))
        Y = pd.DataFrame({f'{c}_{q}': v for c, s in (('cho', '銚子'), ('tat', '館山')) for y in [P[s].reindex(t)] for q, v in zip(('ws', 'u', 'v'), (y.ws, *(z.round(2) for z in uv(y))))}); N = [q for q in ALL if P[q][['temp', 'ws']].reindex(t).notna().all(axis=1).mean() > .5]; q = field(N, t); PAP.append((r, a, b, t, (PR.sea_wind(Y, 'cho') | PR.sea_wind(Y, 'tat')).astype(bool), q, np.array([P[n].ws.reindex(t).values for n in N], float).T[np.arange(len(t))[:, None], q['c']]))
    for x in (0, .5, 1, 1.6, 2):
        o = okx(Q, wc, x); mm = PC.met(w, pd.Series(o.sum(1), I)); E = PE.detect(mm).drop(columns='n', errors='ignore'); E['ty'] = '南東'; ct = PE.cold_types(D, f, E); G = E[~((ct.ctype == 2).values & ~np.asarray(PE.confirmed(D, E), bool))]; fa = c = 0; d = np.abs((dh - dc + 180) % 360 - 180)[mm.values > 0][o[mm.values > 0]]
        for t, l in LN.items():
            i_ = pos.get(t)
            if i_ is None or not mm.iloc[i_]: continue
            j = np.flatnonzero(o[i_]); z = cKDTree(l).query((XY[Q['h'][i_, j]] + XY[Q['c'][i_, j]]) / 2)[0]; fa += (z > 20).sum(); c += len(j)
        hit = [(r.種類, ov(pd.DataFrame(y), a, b) if len(y := PC.clusters(PC.met(s, pd.Series(okx(q, z, x).sum(1), t)))) else False) for r, a, b, t, s, q, z in PAP]; y = k[[ov(G, a, b) for a, b in zip(k.start, k.end)]]; t = pos[pd.Timestamp('2013-12-06 06:00')]
        print('冷たい側', x, 'm/s 未満は風0 | ①②', len(E), '除いた後', len(G), '今の287', len(y), '確認47', int(y.label.notna().sum()), 'CAD30', sum(ov(G, pd.Timestamp(a), pd.Timestamp(b)) for a, b in C30), '論文', sum(h for s, h in hit if s != '局地前線なし'), [h for s, h in hit if s == '局地前線なし'], '20km超', f'{fa / c:.1%}', '風向の差45度以内', f'{(d <= 45.1).mean():.0%}', '2013-12-06 06時', [f"{ALL[Q['h'][t, j]]}-{ALL[Q['c'][t, j]]}" for j in np.flatnonzero(o[t]) if ALL[Q['h'][t, j]] == '銚子'], flush=True)
