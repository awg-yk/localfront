"""①の銚子の風向から南寄りを外し、南寄りは館山だけで見る(銚子は東からの流れ込み = CAD・東風の検出用にする)ときの数(2027-01-02、ユーザーの案)。館山は東〜西のまま。Fujibe (1990) は銚子を北北東〜南南東、館山を南〜西南西に使う
逆に西南西・西まで広げたときも比べる(同日、ユーザーの質問)
使い方: python3 kanto_choshi_direction_test.py <hourly.pkl> <地点.csv> <data> <viewer> <CADの期間.json>"""
from kanto_shear_rule_test import *

NM_ = lambda d: '-' if d != d else '北 北北東 北東 東北東 東 東南東 南東 南南東 南 南南西 南西 西南西 西 西北西 北西 北北西'.split()[int(round(d / 22.5)) % 16]

if __name__ == '__main__':
    X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); k = X[X.excluded.isna()]; C30 = json.load(open(CJ)); ov = lambda G, a, b: bool(((G.start <= pd.Timestamp(b)) & (G.end >= pd.Timestamp(a))).any()); TY = pd.read_csv(f'{D}/front_types.csv').set_index('event').type; M = json.load(open(f'{VW}/events.json'))['events']; C86 = [(e['start'], e['end']) for e in M if e['cls'] == 'cadoh']
    f0 = PR.flags(D); I = f0.index; Q = field(ALL, I); i = np.arange(len(I))[:, None]; WD = np.array([P[n].wd.reindex(I).values for n in ALL], float).T; DF = np.abs((WD[i, Q['h']] - WD[i, Q['c']] + 180) % 360 - 180); ts = lambda s: pd.Timestamp(s.replace('時', ':00')); PAP = []
    for r in pd.read_csv(f'{D}/paper_cases.csv').itertuples():
        a, b = ts(r.期間.split('〜')[0]), ts(f"{r.期間[:4]}-{r.期間.split('〜')[1]}"); t = pd.date_range(a - pd.Timedelta('36h'), b + pd.Timedelta('36h'), freq='h'); uv = lambda x: ((-x.ws * np.sin(np.radians(x.wd))).where(x.ws != 0, 0), (-x.ws * np.cos(np.radians(x.wd))).where(x.ws != 0, 0))
        Y = pd.DataFrame({f'{c}_{q}': v for c, s in (('cho', '銚子'), ('tat', '館山')) for y in [P[s].reindex(t)] for q, v in zip(('ws', 'u', 'v'), (y.ws, *(z.round(2) for z in uv(y))))}); N = [q for q in ALL if P[q][['temp', 'ws']].reindex(t).notna().all(axis=1).mean() > .5]; PAP.append((r, a, b, t, Y, field(N, t)))
    full = PR.SEA_DIR['cho']; print('今の銚子の範囲', full, '館山', PR.SEA_DIR['tat'], 'CAD86', len(C86)); keep = {}
    for nm, d in (('今(北北東〜南西)', full), ('北北東〜南', (22.5, 180)), ('北北東〜南南東(藤部1990)', (22.5, 157.5)), ('北北東〜南東', (22.5, 135)), ('北北東〜東北東', (22.5, 67.5)), ('北北東〜西南西', (22.5, 247.5)), ('北北東〜西', (22.5, 270))):
        PR.SEA_DIR['cho'] = d; f = PR.flags(D); w = (f.sea_cho | f.sea_tat).astype(bool); pw = [(PR.sea_wind(y[4], 'cho') | PR.sea_wind(y[4], 'tat')).astype(bool) for y in PAP]
        for x in ('今', 45):
            if x == 45 and d not in (full, (22.5, 157.5), (22.5, 270)): continue
            o = okx(Q, DF, x); E = PE.detect(PC.met(w, pd.Series(o.sum(1), I))).drop(columns='n', errors='ignore'); E['ty'] = '南東'; ct = PE.cold_types(D, f, E); G = E[~((ct.ctype == 2).values & ~np.asarray(PE.confirmed(D, E), bool))]; y = np.array([ov(G, a, b) for a, b in zip(k.start, k.end)]); z = k[~y]; keep[nm, x] = z
            hit = [(r.論文, r.種類, ov(u, a, b) if len(u := PC.clusters(PC.met(s, pd.Series(okx(q, pd.DataFrame(np.full(q['v'].shape, np.nan)).values, x).sum(1), t)))) else False) for (r, a, b, t, _, q), s in zip(PAP, pw)]
            print(nm, '45度の決まりあり' if x == 45 else '', '| ①の時刻', int(w.sum()), '①②', len(E), '除いた後', len(G), '今の317', int(y.sum()), '確認52', int((y & k.label.notna().values).sum()), 'CAD30', sum(ov(G, a, b) for a, b in C30), 'CAD86', sum(ov(G, a, b) for a, b in C86), '論文', sum(h for _, s, h in hit if s != '局地前線なし'), [n for n, s, h in hit if s != '局地前線なし' and not h], '新しく', sum(not ov(k, a, b) for a, b in zip(G.start, G.end)), flush=True)
    # 西まで広げて新しく加わる事例(今の範囲で自動の判定の後に残るものと重ならないもの)
    R = {}
    for nm, d in (('今', full), ('西', (22.5, 270))):
        PR.SEA_DIR['cho'] = d; f = PR.flags(D); w = (f.sea_cho | f.sea_tat).astype(bool); o = okx(Q, DF, '今'); E = PE.detect(PC.met(w, pd.Series(o.sum(1), I))).drop(columns='n', errors='ignore'); E['ty'] = '南東'; ct = PE.cold_types(D, f, E); R[nm] = E[~((ct.ctype == 2).values & ~np.asarray(PE.confirmed(D, E), bool))], w, E
    PR.SEA_DIR['cho'] = full; A = R['西'][0]; A = A[[not ov(R['今'][0], a, b) for a, b in zip(A.start, A.end)]]; c = P['銚子'].reindex(I); km = P['熊谷'].reindex(I); hh = np.array([n == '銚子' for n in ALL])[Q['h']]; o = okx(Q, DF, '今')
    print('西まで広げて加わる', len(A), '自動で除かれる数 今', len(R['今'][2]) - len(R['今'][0]), '西', len(R['西'][2]) - len(R['西'][0]))
    for a, b in zip(A.start, A.end):
        m = (I >= a) & (I <= b); n_ = (o[m] & ~hh[m]).sum(1); print('  ', a, b, '銚子', c.temp[m].median(), '℃', NM_(c.wd[m].median()), c.ws[m].median(), '熊谷', km.temp[m].median(), '℃', NM_(km.wd[m].median()), km.ws[m].median(), '組の中央値', int(np.median(o[m].sum(1))), '銚子なしで2組以上の割合', f'{(n_ >= 2).mean():.0%}')
    w0 = R['今'][1]; w1 = R['西'][1]; x = (w1 & ~w0).values; print('①に加わる時刻', x.sum(), '銚子', c.temp[x].median(), '℃', c.ws[x].median(), 'その時刻の月', pd.Series(I[x].month).value_counts().to_dict())
    z = keep['北北東〜南南東(藤部1990)', '今']; print('藤部1990で落ちる型', TY.reindex(z.event).value_counts().to_dict(), '全体', TY.reindex(k.event).value_counts().to_dict()); print(z[z.label.notna()][['event', 'start', 'end', 'label']].to_string()); print('番号', z.event.tolist())
    f = f0; s = pd.Series(f.sea_cho.astype(bool).values & ~f.sea_tat.astype(bool).values, I); tw, td = (P['館山'][q].reindex(I) for q in ('ws', 'wd')); j = np.zeros(len(I), bool)
    for r in z.itertuples(): j |= (I >= r.start) & (I <= r.end)
    print('落ちる事例の時刻', j.sum(), '館山の風速の中央値', tw[j].median(), '5 m/s未満', f'{(tw[j] < 5).mean():.0%}', '向き(5以上)', td[j & (tw >= 5).values].value_counts().head(5).to_dict())
