"""冷たい側が静穏のとき、「すれ違い(低気圧性)」だけで数えるのをやめたときの数(2027-01-02、ユーザーの質問: No.1 の 2009-11-05 01時の銚子–香取)。
静穏でも、暖かい側の風が冷たい地点へ向かう(ぶつかる)組は数えるまま
使い方: python3 kanto_calm_passing_test.py <hourly.pkl> <地点.csv> <data> <viewer> <CADの期間.json>"""
from kanto_choshi_direction_test import *

if __name__ == '__main__':
    f = PR.flags(D); I = f.index; w = (f.sea_cho | f.sea_tat).astype(bool); Q = field(ALL, I); i = np.arange(len(I))[:, None]; WS = np.array([P[n].ws.reindex(I).values for n in ALL], float).T; z = np.full(Q['v'].shape, np.nan)
    o = okx(Q, z, '今'); calm = WS[i, Q['c']] <= .2; only = o & calm & ~(Q['hn'] - Q['cn'] > 1e-6); n = o & ~only; cho = np.array([a == '銚子' for a in ALL])[Q['h']]
    X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); k = X[X.excluded.isna()]; C30 = json.load(open(CJ)); ov = lambda G, a, b: bool(((G.start <= pd.Timestamp(b)) & (G.end >= pd.Timestamp(a))).any())
    m = np.zeros(len(I), bool)
    for r in k.itertuples(): m |= (I >= r.start) & (I <= r.end)
    print('317事例の数える組', o[m].sum(), '冷たい側が静穏', (o & calm)[m].sum(), 'うち、すれ違いだけで数えた', only[m].sum(), 'うち暖かい側が銚子', (only & cho)[m].sum())
    def sel(o):
        E = PE.detect(PC.met(w, pd.Series(o.sum(1), I))).drop(columns='n', errors='ignore'); E['ty'] = '南東'; ct = PE.cold_types(D, f, E); return len(E), E[~((ct.ctype == 2).values & ~np.asarray(PE.confirmed(D, E), bool))]
    for nm, q in (('今', o), ('静穏のすれ違いは数えない', n)):
        a, G = sel(q); y = np.array([ov(G, s, e) for s, e in zip(k.start, k.end)]); print(nm, '①②', a, '除いた後', len(G), '今の317', y.sum(), '確認52', (y & k.label.notna().values).sum(), 'CAD30', sum(ov(G, s, e) for s, e in C30), '落ちる', k.event[~y].tolist(), 'そのうち確認済み', k[~y & k.label.notna().values][['event', 'label']].values.tolist()); print('  No.1 の期間', G[(G.start <= '2009-11-05 03:00') & (G.end >= '2009-11-04 12:00')][['start', 'end']].astype(str).values.tolist())
    t = pd.Timestamp('2009-11-05 01:00'); j = I.get_loc(t); print('01時に数える組', [f"{ALL[Q['h'][j, b]]}-{ALL[Q['c'][j, b]]}" for b in np.flatnonzero(o[j])], '直すと', int(n[j].sum())); print(k[k.event == 1][['start', 'end']].to_string())
    for r in pd.read_csv(f'{D}/paper_cases.csv').itertuples():
        ts = lambda s: pd.Timestamp(s.replace('時', ':00')); a, b = ts(r.期間.split('〜')[0]), ts(f"{r.期間[:4]}-{r.期間.split('〜')[1]}"); t = pd.date_range(a - pd.Timedelta('36h'), b + pd.Timedelta('36h'), freq='h'); uv = lambda x: ((-x.ws * np.sin(np.radians(x.wd))).where(x.ws != 0, 0), (-x.ws * np.cos(np.radians(x.wd))).where(x.ws != 0, 0))
        Y = pd.DataFrame({f'{c}_{q}': v for c, s in (('cho', '銚子'), ('tat', '館山')) for y in [P[s].reindex(t)] for q, v in zip(('ws', 'u', 'v'), (y.ws, *(z.round(2) for z in uv(y))))}); N = [q for q in ALL if P[q][['temp', 'ws']].reindex(t).notna().all(axis=1).mean() > .5]; q = field(N, t); W = np.array([P[n].ws.reindex(t).values for n in N], float).T; s = (PR.sea_wind(Y, 'cho') | PR.sea_wind(Y, 'tat')).astype(bool); o_ = okx(q, np.full(q['v'].shape, np.nan), '今'); n_ = o_ & ~((W[np.arange(len(t))[:, None], q['c']] <= .2) & ~(q['hn'] - q['cn'] > 1e-6)); h = [bool(len(u := PC.clusters(PC.met(s, pd.Series(x.sum(1), t)))) and ov(u, a, b)) for x in (o_, n_)]
        print('論文' if h[0] == h[1] else '論文(変わる)', r.論文, h)
