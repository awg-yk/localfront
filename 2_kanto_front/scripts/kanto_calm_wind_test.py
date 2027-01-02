"""静穏(風速 0.2 m/s 以下。気象庁の記録では風向がない)の扱いの確かめ(2027-01-02、ユーザーの指摘: No.1 の21時、鉾田(0.1 m/s、風向なし)と鹿嶋・香取の組が青になる)。今は風速がちょうど 0 のときだけ風 0 とし、0.1・0.2 m/s で風向のない地点は「風の観測なし」になって、組に数えない。風 0 として数えたときの違いを調べる
使い方: python3 kanto_calm_wind_test.py <hourly.pkl> <地点.csv> <data>"""
import sys, pickle
import numpy as np, pandas as pd
import kanto_grid as K, kanto_profile_runs as PR, kanto_profile_events as PE, kanto_pair_count as PC
from kanto_common import load_stations
HP, SPT, D = sys.argv[1:4]; CALM = 0.2
P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); ALL = [n for n in S if n in P]; P = {n: P[n][~P[n].index.duplicated()] for n in ALL}


def count(N, t, fix):
    xy = np.asarray(K.station_xy(S, N), float); A, B = PC.net(S, N, xy); T, ws, wd = (np.array([P[n][k].reindex(t).values for n in N], float).T for k in ('temp', 'ws', 'wd')); z = (ws <= CALM) & np.isnan(wd) if fix else ws == 0; r = np.radians(wd); return *PC.counted(T, np.where(z | (ws == 0), 0, -ws * np.cos(r)), np.where(z | (ws == 0), 0, -ws * np.sin(r)), xy, A, B), ws, wd, A, B


if __name__ == '__main__':
    f = PR.flags(D); I = f.index; w = (f.sea_cho | f.sea_tat).astype(bool); syn = lambda a, b: (f.dep[a:b].dropna() >= PE.COLD_H).mean() >= PE.COLD_SHARE and f.turn[a:b].mean() <= -PE.TURN
    R = {k: count(ALL, I, k) for k in (False, True)}; ws, wd = R[False][5:7]; m = np.isnan(wd) & np.isfinite(ws); print('風速があって風向がない', m.sum(), f'{m.sum() / np.isfinite(ws).sum():.2%}', '風速の内訳', pd.Series(ws[m]).value_counts().head(8).to_dict()); print('風速0.2以下で風向がある', (np.isfinite(wd) & (ws <= .2)).sum(), ' 風速ちょうど0', (ws == 0).sum())
    X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); k = X[X.excluded.isna()]; E = {}; n = {q: pd.Series(R[q][2].sum(1), I) for q in R}; on = np.zeros(len(I), bool)
    for a, b in zip(k.start, k.end): on |= (I >= a) & (I <= b)
    print('240事例の期間で数える組', int(n[False][on].sum()), '→', int(n[True][on].sum()), ' 検出の表と一致', bool((PC.read(D).n.reindex(I).values == n[False].values).all()))
    for q in R: E[q] = PC.clusters(PC.met(w, n[q])); E[q]['syn'] = [syn(a, b) for a, b in zip(E[q].start, E[q].end)]; print('静穏を0にする' if q else '今', '①②を満たす', len(E[q]), ' 総観の形を除く', int((~E[q].syn).sum()))
    ov = lambda G, a, b: G[(G.start <= b) & (G.end >= a)]; G = E[True]; O = E[False]; z = k[[not len(ov(G, a, b)) for a, b in zip(k.start, k.end)]]; print('240のうち消える', z.event.tolist())
    ch = []
    for e in k.itertuples():
        q = ov(G, e.start, e.end); p = ov(O, e.start, e.end)
        if len(q) and (q.start.min(), q.end.max(), len(q)) != (p.start.min(), p.end.max(), len(p)): ch.append((e.event, f'{p.start.min():%m/%d %H}〜{p.end.max():%d %H}', f'{q.start.min():%m/%d %H}〜{q.end.max():%d %H}'))
    print('期間が変わる', len(ch), ch); y = G[~G.syn.values & np.array([not len(ov(O, a, b)) for a, b in zip(G.start, G.end)])]; print('新しく入る(総観の形を除く)', len(y)); print(y[['start', 'end', 'n']].to_string()); s = [(str(a)[:13]) for a, b, c in zip(G.start, G.end, G.syn) if c and len(ov(k, a, b))]; print('240のうち総観の形になる', s)
    ts = lambda s: pd.Timestamp(s.replace('時', ':00')); uv = lambda x: ((-x.ws * np.sin(np.radians(x.wd))).where(x.ws != 0, 0), (-x.ws * np.cos(np.radians(x.wd))).where(x.ws != 0, 0)); h = {False: 0, True: 0}
    for r in pd.read_csv(f'{D}/paper_cases.csv').itertuples():
        a, b = ts(r.期間.split('〜')[0]), ts(f"{r.期間[:4]}-{r.期間.split('〜')[1]}"); t = pd.date_range(a - pd.Timedelta('36h'), b + pd.Timedelta('36h'), freq='h'); Y = pd.DataFrame({f'{c}_{q}': v for c, s in (('cho', '銚子'), ('tat', '館山')) for y in [P[s].reindex(t)] for q, v in zip(('ws', 'u', 'v'), (y.ws, *(z.round(2) for z in uv(y))))}); g = (PR.sea_wind(Y, 'cho') | PR.sea_wind(Y, 'tat')).astype(bool); N = [q for q in ALL if P[q][['temp', 'ws']].reindex(t).notna().all(axis=1).mean() > .5]; o = []
        for q in R: c = PC.clusters(PC.met(g, pd.Series(count(N, t, q)[2].sum(1), t))); hit = bool(len(ov(c, a, b))); o.append(hit); h[q] += hit and r.種類 != '局地前線なし'
        if o[0] != o[1] or r.種類 == '局地前線なし': print(r.論文, r.種類, '今', o[0], '→', o[1])
    print('論文', h)
