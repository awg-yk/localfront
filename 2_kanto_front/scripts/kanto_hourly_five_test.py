"""② の5 ℃を毎時の条件にして、①〜③がそろう時間が6時間以上続く(1時間の途切れは可)事例を一から選ぶ(試し、2026-12-27、ユーザーの指摘「5 ℃に届かない時間は局地前線とはいえない」)。
総観規模の前線の形、天気図などの判定、寒冷前線の前で切ることは、今の決まりを同じように当てはめる。使い方: python3 kanto_hourly_five_test.py <data>"""
import sys; D = sys.argv[1]; sys.argv = ['x', '', '', '', '', 'D']
import numpy as np, pandas as pd
import kanto_profile_runs as PR, kanto_profile_events as PE
from kanto_profile_eval import events
f = PR.flags(D); I = f.index; w = (f.sea_cho | f.sea_tat).values; one = pd.Timedelta('1h')
R = pd.read_csv(f'{D}/pair5_lines.csv.gz', parse_dates=['t']); R = R[R.k == 1]; line = np.asarray(I.isin(R.t)); a5 = (pd.read_csv(f'{D}/pair5_any.csv.gz', parse_dates=['t']).set_index('t')['dt'].reindex(I) >= 5).values
q = R.sort_values('len').groupby('t')[['dv', 'de']].last().reindex(I); g = (f.dep >= PE.COLD_H).astype(float).where(f.dep.notna())
syn = lambda a, b: g[a:b].mean() >= PE.COLD_SHARE and not q.de[a:b].median() > q.dv[a:b].median() and f.turn[a:b].mean() <= -PE.TURN
X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); K = X[X.excluded.isna()]; J = X[X.excluded.isin(['総観規模の前線', '局地前線ではない'])]; Pf = pd.read_csv(f'{D}/profile_events.csv', parse_dates=['start', 'end']).set_index('no'); FP = pd.read_csv(f'{D}/event_front_passage.csv', parse_dates=['front_in']).set_index('event').front_in
ok = pd.Series(w & line & a5, I); E0 = events(ok.values, I, 6); n = dict(満たす=len(E0)); out = []; c = dict(形=0, 判定=0, 切る=0)
for e in E0.itertuples():
    a, b = e.start, e.end
    if syn(a, b): c['形'] += 1; continue
    if ((J.start <= b) & (J.end >= a)).any(): c['判定'] += 1; continue
    for i in Pf.index[(Pf.start <= b) & (Pf.end >= a)]:
        t = FP.get(i)
        if t is not None and a <= t <= b: b = t - one
    v = events(ok[a:b].values, ok[a:b].index, 6) if b >= a else []
    if len(v) == 0: c['切る'] += 1; continue
    k = K[(K.start <= b) & (K.end >= a)]; out.append((v.start.iloc[0], v.end.iloc[-1], k.event.tolist()))
F = pd.DataFrame(out, columns=['start', 'end', 'now']); F['dur'] = ((F.end - F.start) / one).astype(int) + 1; got = {i for v in F.now for i in v}; print('①〜③', len(E0), c, '→', len(F), ' 今の事例と重ならない', [(str(r.start), r.dur) for r in F.itertuples() if not r.now], ' 今の1事例が2つに', [(i, sum(i in v for v in F.now)) for i in got if sum(i in v for v in F.now) > 1])
lost = K[~K.event.isin(got)]; good = K.label.fillna('').str.contains('局地前線|CAD') & ~K.label.fillna('').str.contains('判断できない|微妙'); print('外れる', len(lost), '確認済み残る', int((good & K.event.isin(got)).sum()), '/', int(good.sum()), ' CAD', int((K.cad & K.event.isin(got)).sum()), '/', int(K.cad.sum()), ' 期間の中央値', F.dur.median(), ' 確認済みで外れる', lost.event[good].tolist())
h = [ (int((~ok[a:b]).sum()), len(ok[a:b])) for a, b in zip(K.start, K.end)]; m = (np.array([(int((~pd.Series(a5, I)[a:b]).sum())) for a, b in zip(K.start, K.end)])); print('今の274事例の時間', sum(x[1] for x in h), ' 5 ℃未満', m.sum(), round(m.sum() / sum(x[1] for x in h) * 100), '%'); h = [int((~pd.Series(a5, I)[a:b]).sum()) for a, b in zip(F.start, F.end)]; print('毎時にした事例の時間', F.dur.sum(), ' 5 ℃未満(途切れ)', sum(h), round(sum(h) / F.dur.sum() * 100), '%')
T = pd.read_csv(f'{D}/paper_cases.csv')
for r in T.itertuples():
    a = pd.Timestamp(r.期間.split('〜')[0].replace('時', ':00')); b = pd.Timestamp(r.期間[:4] + '-' + r.期間.split('〜')[1].replace('時', ':00'))
    if a.year >= 2009: v = F[(F.start <= b) & (F.end >= a)]; print(' ', r.論文, r.期間, 'あり' if len(v) else 'なし', '今', len(K[(K.start <= b) & (K.end >= a)]))
for i in lost.event: pass
print('外れる', lost.event.tolist())
S = pd.read_csv(f'{D}/speed_hourly.csv', parse_dates=['t']); S = S[S.speed.notna()]; s5 = pd.Series(a5, I).reindex(S.t).values; print('毎時の速度の絶対値の中央値 5℃以上', round(S.speed.abs()[s5].median(), 2), len(S[s5]), ' 5℃未満', round(S.speed.abs()[~s5].median(), 2), len(S[~s5]))
