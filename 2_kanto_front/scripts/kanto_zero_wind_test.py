"""条件②の風の2つの 1 m/s(暖かい側だけに海からの風・ぶつかるかすれ違う)を「0 より大きい」にしたときの試し(2027-01-02、ユーザーの質問)。
  a = 暖かい側の南風か東風の成分の下限、b = 冷たい側の同じ成分の上限、d = ぶつかり・すれ違いの差の下限。いずれも 0 は「0 より大きい」(冷たい側は 0 以下)
使い方: python3 kanto_zero_wind_test.py <hourly.pkl> <地点.csv> <data> <viewer> [CADの期間.json]"""
import sys, json, pickle
import numpy as np, pandas as pd
import kanto_grid as K, kanto_profile_runs as PR, kanto_profile_events as PE, kanto_pair_count as PC
from kanto_common import load_stations
from scipy.spatial import cKDTree
HP, SPT, D, VW = sys.argv[1:5]; CJ = sys.argv[5] if len(sys.argv) > 5 else None
CASES = {'今(1・1・1)': (1, 1, 1), '両方0(0・0・0)': (0, 0, 0), '海の風だけ0(0・0・1)': (0, 0, 1), 'ぶつかりだけ0(1・1・0)': (1, 1, 0), '暖かい側だけ0(0・1・0)': (0, 1, 0)}
P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); ALL = [n for n in S if n in P]; P = {n: P[n][~P[n].index.duplicated()] for n in ALL}


def field(N, t):
    xy = np.asarray(K.station_xy(S, N), float); A, B = PC.net(S, N, xy); T, ws, wd = (np.array([P[n][k].reindex(t).values for n in N], float).T for k in ('temp', 'ws', 'wd')); r = np.radians(wd); z = ws == 0; V, U = np.where(z, 0, -ws * np.cos(r)), np.where(z, 0, -ws * np.sin(r))
    d = T[:, A] - T[:, B]; DS = np.hypot(*(xy[A] - xy[B]).T); v = (np.abs(d) / np.minimum(DS, 10) * 10).round(3) >= 5; w = d > 0; h, c = np.where(w, A, B), np.where(w, B, A); i = np.arange(len(t))[:, None]; n = (xy[c] - xy[h]) / DS[None, :, None]; nx, ny = n[..., 0], n[..., 1]; u1, v1, u2, v2 = U[i, h], V[i, h], U[i, c], V[i, c]
    return dict(v=v, h=h, c=c, v1=v1, v2=v2, e1=-u1, e2=-u2, hn=u1 * nx + v1 * ny, cn=u2 * nx + v2 * ny, hp=u1 * ny - v1 * nx, cp=u2 * ny - v2 * nx)


def ok(q, a, b, d):
    up = lambda x, k: x >= k if k else x > 1e-9; lo = lambda x, k: x < k if k else x <= 1e-9
    return q['v'] & (up(q['v1'], a) & lo(q['v2'], b) | up(q['e1'], a) & lo(q['e2'], b)) & (up(q['hn'] - q['cn'], d) | up(q['hp'] - q['cp'], d) & (q['cp'] <= 1e-9) & (q['hp'] > 1e-9))


if __name__ == '__main__':
    f = PR.flags(D); I = f.index; w = (f.sea_cho | f.sea_tat).astype(bool); Q = field(ALL, I); X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); k = X[X.excluded.isna()]; bad = X[X.label.fillna('').str.contains('ではない') | X.excluded.fillna('').str.contains('総観|ではない')]; C30 = json.load(open(CJ)) if CJ else []
    ov = lambda G, a, b: bool(((G.start <= b) & (G.end >= a)).any()); ts = lambda s: pd.Timestamp(s.replace('時', ':00')); pos = {t: i for i, t in enumerate(I)}; M = json.load(open(f'{VW}/events.json')); xy = np.array([[s['lon'] * 90, s['lat'] * 111] for s in M['st']]); ix = [[s['n'] for s in M['st']].index(n.split('（')[0]) if n.split('（')[0] in [s['n'] for s in M['st']] else [s['n'] for s in M['st']].index(n) for n in ALL]; XY = xy[ix]; LN = {}
    for e in M['events']:
        for z in json.load(open(f"{VW}/ev_{e['id']}.json"))['frames']:
            L = [l for l in z['lines'] if l['ok']]
            if L: LN[pd.Timestamp(z['t'])] = np.array(L[0]['p']) * [90, 111]
    PAP = []
    for r in pd.read_csv(f'{D}/paper_cases.csv').itertuples():
        a, b = ts(r.期間.split('〜')[0]), ts(f"{r.期間[:4]}-{r.期間.split('〜')[1]}"); t = pd.date_range(a - pd.Timedelta('36h'), b + pd.Timedelta('36h'), freq='h'); uv = lambda x: ((-x.ws * np.sin(np.radians(x.wd))).where(x.ws != 0, 0), (-x.ws * np.cos(np.radians(x.wd))).where(x.ws != 0, 0))
        Y = pd.DataFrame({f'{c}_{q}': v for c, s in (('cho', '銚子'), ('tat', '館山')) for y in [P[s].reindex(t)] for q, v in zip(('ws', 'u', 'v'), (y.ws, *(z.round(2) for z in uv(y))))}); N = [q for q in ALL if P[q][['temp', 'ws']].reindex(t).notna().all(axis=1).mean() > .5]; PAP.append((r, a, b, t, (PR.sea_wind(Y, 'cho') | PR.sea_wind(Y, 'tat')).astype(bool), field(N, t)))
    RES = {}
    for name, c in CASES.items():
        o = ok(Q, *c); m = PC.met(w, pd.Series(o.sum(1), I)); E = PE.detect(m).drop(columns='n', errors='ignore'); E['ty'] = '南東'; ct = PE.cold_types(D, f, E); G = E[~((ct.ctype == 2).values & ~np.asarray(PE.confirmed(D, E), bool))]; RES[name] = G; fa = n = 0
        for t, l in LN.items():
            i = pos.get(t)
            if i is None or not m.iloc[i]: continue
            j = np.flatnonzero(o[i]); q = cKDTree(l).query((XY[Q['h'][i, j]] + XY[Q['c'][i, j]]) / 2)[0]; fa += (q > 20).sum(); n += len(j)
        hit = [(r.種類, ov(pd.DataFrame(x), a, b) if len(x := PC.clusters(PC.met(g, pd.Series(ok(z, *c).sum(1), t)))) else False) for r, a, b, t, g, z in PAP]
        y = k[[ov(G, a, b) for a, b in zip(k.start, k.end)]]; print(name, '①②', len(E), ' 総観の形を除く', len(G), ' 組', int(o[m.values > 0].sum()), ' 今の257が残る', len(y), ' 確認45', int(y.label.notna().sum()), ' 新しい', sum(not ov(k, a, b) and not ov(X, a, b) for a, b in zip(G.start, G.end)), ' 人が外した18のうち入る', sum(ov(G, a, b) for a, b in zip(bad.start, bad.end)), '/', len(bad), ' 線から20km超', f'{fa / n:.1%}', ' CAD30', sum(ov(G, pd.Timestamp(a), pd.Timestamp(b)) for a, b in C30), ' 論文', sum(h for s, h in hit if s != '局地前線なし'), [h for s, h in hit if s == '局地前線なし'], ' 長さの中央値', ((G.end - G.start) / pd.Timedelta('1h') + 1).median(), flush=True)
    G = RES['両方0(0・0・0)']; z = k[[not ov(G, a, b) for a, b in zip(k.start, k.end)]]; print('両方0で外れる', [(int(a), b) for a, b in zip(z.event, z.label)]); i = pos[pd.Timestamp('2009-11-04 23:00')]
    for name in list(CASES)[:2]: print(name, 'No.1 23時', [f"{ALL[Q['h'][i, j]]}-{ALL[Q['c'][i, j]]}" for j in np.flatnonzero(ok(Q, *CASES[name])[i])])
    d = PC.read(D).n.reindex(I).values; print('今の表と一致', bool((d == ok(Q, 1, 1, 1).sum(1)).all()))
