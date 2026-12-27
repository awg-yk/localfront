"""①(海からの風)の「6時間以上」を外したときの数(試し、2026-12-27、ユーザーの質問)。② は候補の期間に一度でも、どこかの隣どうしで 5 ℃以上。人の判断で外す前の数。
使い方: python3 kanto_wind_duration_test.py <data>"""
import sys; D = sys.argv[1]; sys.argv = ['x', '', '', '', '', 'D']
import numpy as np, pandas as pd
import kanto_profile_runs as PR, kanto_profile_events as PE
from kanto_profile_eval import truth, hit, events
f = PR.flags(D); I = f.index; w = (f.sea_cho | f.sea_tat).values; R = pd.read_csv(f'{D}/pair5_lines.csv.gz', parse_dates=['t']); R = R[R.k == 1]; line = np.asarray(I.isin(R.t)); a5 = pd.read_csv(f'{D}/pair5_any.csv.gz', parse_dates=['t']).set_index('t')['dt'].reindex(I) >= 5; q = R.sort_values('len').groupby('t')[['dv', 'de']].last().reindex(I); g = (f.dep >= PE.COLD_H).astype(float).where(f.dep.notna()); T = truth(D); H = pd.Timedelta('1h')
print('前線の線がある時刻', line.sum(), ' うち海からの風', (line & w).sum())
syn = lambda E: E[np.array([not (g[a:b].mean() >= PE.COLD_SHARE and not q.de[a:b].median() > q.dv[a:b].median() and f.turn[a:b].mean() <= -PE.TURN) for a, b in zip(E.start, E.end)], bool)].reset_index(drop=True); any5 = lambda E: E[[bool(a5[a:b].any()) for a, b in zip(E.start, E.end)]].reset_index(drop=True); ins = lambda E, G: E[[bool(((G.start <= a) & (G.end >= b)).any()) for a, b in zip(E.start, E.end)]].reset_index(drop=True)
def row(n, W, L):
    W2 = any5(W); E = ins(L, W2) if W is not L else W2; F = syn(E); print(f'{n}: ① {len(W)} → ② {len(W2)} → ③ {len(E)} → ④ {len(F)} |', {k: f'{hit(F, T[k])}/{len(T[k])}' for k in ('局地20', '違う10', '日:違う', '総観15', 'CAD85')}); return F
A = row('今(①6時間、③6時間)', events(w, I, 6), events(w & line, I, 6)); B = row('①の6時間だけ外す', events(w, I, 1), events(w & line, I, 6)); print('同じ事例か', set(zip(A.start, A.end)) == set(zip(B.start, B.end)))
C = row('③も外す(1時間でも)', events(w, I, 1), events(w & line, I, 1)); L = (C.end - C.start) / H + 1; print('  そのうち6時間未満', int((L < 6).sum()), ' 1〜2時間', int((L <= 2).sum())); W1 = events(w, I, 1); d = (W1.end - W1.start) / H + 1; print('風の期間の長さ', pd.cut(d, [0, 2, 5, 11, 999]).value_counts(sort=False).to_dict())
