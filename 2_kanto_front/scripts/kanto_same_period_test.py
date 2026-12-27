"""②(どこかの隣どうしで 5 ℃以上)を見る期間を、③の前線の期間にそろえたときの数(試し、2026-12-27、ユーザーの指摘)。
使い方: python3 kanto_same_period_test.py <data> <event_exclusions.csv(切ったあとの一覧)>"""
import sys; D, XP = sys.argv[1:3]; sys.argv = ['x', '', '', '', '', 'D']
import numpy as np, pandas as pd
import kanto_profile_runs as PR, kanto_profile_events as PE
from kanto_profile_eval import truth, hit, events
f = PR.flags(D); I = f.index; w = (f.sea_cho | f.sea_tat).values; R = pd.read_csv(f'{D}/pair5_lines.csv.gz', parse_dates=['t']); R = R[R.k == 1]; line = np.asarray(I.isin(R.t)); dt = pd.read_csv(f'{D}/pair5_any.csv.gz', parse_dates=['t']).set_index('t')['dt'].reindex(I); a5 = dt >= 5; q = R.sort_values('len').groupby('t')[['dv', 'de']].last().reindex(I); g = (f.dep >= PE.COLD_H).astype(float).where(f.dep.notna()); T = truth(D)
syn = lambda E: E[np.array([not (g[a:b].mean() >= PE.COLD_SHARE and not q.de[a:b].median() > q.dv[a:b].median() and f.turn[a:b].mean() <= -PE.TURN) for a, b in zip(E.start, E.end)], bool)].reset_index(drop=True); X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); X3 = X[X.event <= 300]; Y = pd.read_csv(XP, parse_dates=['start', 'end']); Y = Y[Y.excluded.isna()]; C = pd.read_csv(f'{D}/paper_cases.csv')
def paper(E): return [r.論文 for r in C.itertuples() if (a := pd.Timestamp(r.期間.split('〜')[0].replace('時', ':00'))).year >= 2010 and ((E.start <= pd.Timestamp(r.期間[:4] + '-' + r.期間.split('〜')[1].replace('時', ':00'))) & (E.end >= a)).any()]
L = events(w & line, I, 6); W = events(w, I, 1); one = lambda E: E[[bool(a5[a:b].any()) for a, b in zip(E.start, E.end)]].reset_index(drop=True); big = lambda a, b: W[(W.start <= a) & (W.end >= b)].iloc[0]
sets = {'今(風が続く間に一度でも)': L[[bool(a5[big(a, b).start:big(a, b).end].any()) for a, b in zip(L.start, L.end)]].reset_index(drop=True), '前線の期間中に一度でも': one(L), '毎時 5 ℃が6時間': events(w & line & a5.values, I, 6)}
for n, E in sets.items():
    F = syn(E); lost = [int(r.event) for r in X3.itertuples() if not ((F.start <= r.end) & (F.end >= r.start)).any()]; p = paper(F); print(n, '①〜③', len(E), ' ④の形を外す', len(F), {k: hit(F, T[k]) for k in ('局地20', '違う10', 'CAD85')}, '2010年以降の論文の事例', len(p), '外れる300事例', len(lost), lost[:12])
m = [dt[a:b].max() for a, b in zip(Y.start, Y.end)]; o = Y[[not v >= 5 for v in m]]; print('切ったあとの一覧', len(Y), '→', len(Y) - len(o), '外れる', [(int(e), round(v, 1)) for e, v in zip(Y.event, m) if not v >= 5])
