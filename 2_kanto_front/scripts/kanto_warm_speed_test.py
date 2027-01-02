"""条件②の風を「暖かい側の風向が ① の海からの風の風向に入り、風速が冷たい側より大きい」にしたときの試し(2027-01-02、ユーザーの質問。前の試し kanto_warm_direction_test.py に風速を足したもの)。静穏は風向なし = 入らない
使い方: python3 kanto_warm_speed_test.py <hourly.pkl> <地点.csv> <data> <viewer> <CADの期間.json>"""
import sys, json
import numpy as np, pandas as pd
import kanto_zero_wind_test as Z
from kanto_zero_wind_test import *
R1 = {'北北東〜南西(銚子)': (22.5, 225), '東〜西(館山)': (90, 270), '北北東〜西(両方)': (22.5, 270)}


def dirs(N, t): return np.array([P[n].wd.where(P[n].ws > 0).reindex(t).values for n in N], float).T


def spd(N, t): return np.array([P[n].ws.reindex(t).values for n in N], float).T


def cases(q, W, cho, tat, WS):
    i = np.arange(len(W))[:, None]; wh, wc = W[i, q['h']], W[i, q['c']]; r = lambda x, k: (x >= R1[k][0] - .1) & (x <= R1[k][1] + .1); A, B, C = R1; c, t = np.asarray(cho, bool)[:, None], np.asarray(tat, bool)[:, None]
    a = lambda x: c & r(x, A) | t & r(x, B)
    g = WS[i, q['h']] > WS[i, q['c']]; cy = (q['hn'] - q['cn'] > 1e-9) | (q['hp'] - q['cp'] > 1e-9); z = q['v'] & r(wh, C)
    return {'今': ok(q, 0, 0, 0), '北北東〜南西・暖が強い': q['v'] & r(wh, A) & g, '北北東〜西・暖が強い': z & g, '①を満たす地点の範囲・暖が強い': q['v'] & a(wh) & g, '北北東〜西・暖が強い・収束か低気圧性の差': z & g & cy, '北北東〜西・暖が2倍以上': z & (WS[i, q['h']] >= 2 * WS[i, q['c']])}, z & r(wc, C)


if __name__ == '__main__':
    f = PR.flags(D); I = f.index; w = (f.sea_cho | f.sea_tat).astype(bool); Q = field(ALL, I); O, both = cases(Q, dirs(ALL, I), f.sea_cho, f.sea_tat, spd(ALL, I)); X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); k = X[X.excluded.isna()]; bad = X[X.label.fillna('').str.contains('ではない') | X.excluded.fillna('').str.contains('総観|ではない')]; C30 = json.load(open(CJ))
    ov = lambda G, a, b: bool(((G.start <= b) & (G.end >= a)).any()); ts = lambda s: pd.Timestamp(s.replace('時', ':00')); M = json.load(open(f'{VW}/events.json')); nm = [s['n'].split('（')[0] for s in M['st']]; xy = np.array([[s['lon'] * 90, s['lat'] * 111] for s in M['st']]); XY = xy[[nm.index(n.split('（')[0]) for n in ALL]]; hat = ALL.index('鳩山'); pos = {t: i for i, t in enumerate(I)}; LN = {}
    for e in M['events']:
        for z in json.load(open(f"{VW}/ev_{e['id']}.json"))['frames']:
            L = [l for l in z['lines'] if l['ok']]
            if L: LN[pd.Timestamp(z['t'])] = np.array(L[0]['p']) * [90, 111]
    PAP = []
    for r in pd.read_csv(f'{D}/paper_cases.csv').itertuples():
        a, b = ts(r.期間.split('〜')[0]), ts(f"{r.期間[:4]}-{r.期間.split('〜')[1]}"); t = pd.date_range(a - pd.Timedelta('36h'), b + pd.Timedelta('36h'), freq='h'); uv = lambda x: ((-x.ws * np.sin(np.radians(x.wd))).where(x.ws != 0, 0), (-x.ws * np.cos(np.radians(x.wd))).where(x.ws != 0, 0))
        Y = pd.DataFrame({f'{c}_{q}': v for c, s in (('cho', '銚子'), ('tat', '館山')) for y in [P[s].reindex(t)] for q, v in zip(('ws', 'u', 'v'), (y.ws, *(z.round(2) for z in uv(y))))}); N = [q for q in ALL if P[q][['temp', 'ws']].reindex(t).notna().all(axis=1).mean() > .5]; c, h = PR.sea_wind(Y, 'cho'), PR.sea_wind(Y, 'tat'); PAP.append((r, a, b, t, (c | h).astype(bool), cases(field(N, t), dirs(N, t), c, h, spd(N, t))[0]))
    for name, o in O.items():
        m = PC.met(w, pd.Series(o.sum(1), I)); E = PE.detect(m).drop(columns='n', errors='ignore'); E['ty'] = '南東'; ct = PE.cold_types(D, f, E); G = E[~((ct.ctype == 2).values & ~np.asarray(PE.confirmed(D, E), bool))]; s = (o & both)[m.values > 0].sum() / o[m.values > 0].sum(); h = PE.detect(PC.met(w, pd.Series((o & (Q['h'] != hat) & (Q['c'] != hat)).sum(1), I))); fa = n = 0
        for t, l in LN.items():
            i = pos.get(t)
            if i is None or not m.iloc[i]: continue
            j = np.flatnonzero(o[i]); q = cKDTree(l).query((XY[Q['h'][i, j]] + XY[Q['c'][i, j]]) / 2)[0]; fa += (q > 20).sum(); n += len(j)
        hit = [(r.種類, ov(pd.DataFrame(x), a, b) if len(x := PC.clusters(PC.met(g, pd.Series(z[name].sum(1), t)))) else False) for r, a, b, t, g, z in PAP]; y = k[[ov(G, a, b) for a, b in zip(k.start, k.end)]]
        print(name, '| ①②', len(E), '除いた後', len(G), '今の287が残る', len(y), '確認47', int(y.label.notna().sum()), '新しい', sum(not ov(k, a, b) and not ov(X, a, b) for a, b in zip(G.start, G.end)), '| 寒い側も海からの風向の組', f'{s:.0%}', '線から20km超', f'{fa / n:.1%}', '| CAD30', sum(ov(G, pd.Timestamp(a), pd.Timestamp(b)) for a, b in C30), '論文', sum(h_ for s_, h_ in hit if s_ != '局地前線なし'), [h_ for s_, h_ in hit if s_ == '局地前線なし'], '| 鳩山を除くと外れる', sum(not ov(h, a, b) for a, b in zip(G.start, G.end)) if len(h) else '-', '長さ', ((G.end - G.start) / pd.Timedelta('1h') + 1).median(), flush=True)
    V_ = spd(ALL, I); r0 = np.arange(len(I))[:, None]; wd_ = dirs(ALL, I)[r0, Q['h']]; z0 = Q['v'] & (wd_ >= 22.4) & (wd_ <= 270.1); g0 = V_[r0, Q['h']] > V_[r0, Q['c']]; print('5 ℃以上で暖かい側が海からの風向の組のうち、暖かい側が強い', f'{g0[z0].mean():.0%}', ' 収束でも低気圧性でもない', f"{(~((Q['hn'] - Q['cn'] > 1e-9) | (Q['hp'] - Q['cp'] > 1e-9)))[z0 & g0].mean():.0%}")
    for b in ('鹿嶋', '香取', '横芝光'): x, y = V_[:, ALL.index('銚子')], V_[:, ALL.index(b)]; u = np.isfinite(x + y); print('前線に関係なく全時刻で 銚子 >', b, f'{(x > y)[u].mean():.0%}', '平均', np.nanmean(x).round(1), np.nanmean(y).round(1))
    W = dirs(ALL, I); r_ = np.arange(len(I))[:, None]; df = np.abs((W[r_, Q['h']] - W[r_, Q['c']] + 180) % 360 - 180)   # 2地点の風向の差(どちらかが静穏なら nan)
    for name, o in O.items():
        z = o[PC.met(w, pd.Series(o.sum(1), I)).values > 0]; g = df[PC.met(w, pd.Series(o.sum(1), I)).values > 0][z]; print(name, '組', len(g), '風向の差が45度以内', f'{(g <= 45.1).mean():.0%}', '22.5度以内', f'{(g <= 22.6).mean():.0%}', '寒い側が静穏', f'{np.isnan(g).mean():.0%}')
    for t in ('2009-11-04 21:00', '2009-11-04 23:00'):
        i = pos[pd.Timestamp(t)]; print(t, {n: [f"{ALL[Q['h'][i, j]]}-{ALL[Q['c'][i, j]]}" for j in np.flatnonzero(o[i])] for n, o in O.items() if n in ('今', '北北東〜西・暖が強い')})
    # ユーザーが以前おかしいと指摘した形(銚子・鹿嶋・香取がどちらも南西風で銚子が強い)。12月6日6時
    for y in range(2009, 2025):
        t = pd.Timestamp(f'{y}-12-06 06:00'); i = pos.get(t)
        if i is None: continue
        g = [f"{ALL[Q['h'][i, j]]}-{ALL[Q['c'][i, j]]}" for j in np.flatnonzero(O['北北東〜西・暖が強い'][i]) if ALL[Q['h'][i, j]] == '銚子']
        if g: print(t, g, '今も数える', [x for x in g if x in [f"{ALL[Q['h'][i, j]]}-{ALL[Q['c'][i, j]]}" for j in np.flatnonzero(O['今'][i])]], {n: (float(P[n].ws[t]), float(P[n].wd[t]), float(P[n].temp[t])) for n in ('銚子', '鹿嶋', '香取')})
