"""銚子の風速計の移設(2023-12-06、高さ 28.2 m → 10.0 m。気象庁のお知らせ 2023-09-29・11-06)が、事例の検出にどれだけ響くかの見積もり(採用した条件は変えない)。
移設後の風速が移設前の何倍になったかを、近くの地点(勝浦・大島・三宅島・成田)との比の変化で見積もり(11〜3月の平均風速)、移設後だけ銚子のしきい値 5 m/s を同じ割合で下げて、事例を作り直す。
使い方: python3 kanto_choshi_move.py <hourly.pkl> <data>"""
import sys, pickle
import numpy as np, pandas as pd
import kanto_profile_runs as PR, kanto_profile_events as PE
from kanto_profile_eval import events
HP, D = sys.argv[1:3]; T0 = pd.Timestamp('2023-12-06 09:00')
P = pd.read_csv(f'{D}/profile_hourly.csv.gz', index_col=0, parse_dates=True); f = PR.flags_of(P); A = pickle.load(open(HP, 'rb')); g = lambda n: A[n][~A[n].index.duplicated()].ws.reindex(P.index); c = g('銚子'); post = P.index >= T0; pre = (P.index >= '2013-11-01') & ~post; q = {}
for n in ('勝浦', '大島', '三宅島', '成田'): x = g(n); ok = (c.notna() & x.notna()).values; q[n] = (c[ok & post].mean() / x[ok & post].mean()) / (c[ok & pre].mean() / x[ok & pre].mean())
k = float(np.median(list(q.values()))); print('移設後の風速 ÷ 移設前(近くの地点との比): ', {a: round(b, 2) for a, b in q.items()}, '中央値', round(k, 2), '→ しきい値', round(5 * k, 1))
R = pd.read_csv(f'{D}/profile_runs.csv.gz', parse_dates=['t']).iloc[PE.front_lines(D)[3]]; ln = np.asarray(f.index.isin(R.t)); X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); X = X[X.excluded.isna()]; w = lambda s: np.where(s.dt.month >= 11, s.dt.year, s.dt.year - 1)


def run(cho):
    E = events((cho | f.sea_tat).values & ln, f.index, PE.DUR); return E[(PE.cold_types(D, f, E).ctype != 2).values].reset_index(drop=True)


PR.SEA = 5 * k; low = PR.sea_wind(P, 'cho'); PR.SEA = 5; E0 = run(f.sea_cho); E1 = run(f.sea_cho | (low & post)); ov = lambda a, b: np.array([((b.start <= r.end) & (b.end >= r.start)).any() for r in a.itertuples()])
print('検出(人の判定で外す前)', len(E0), '→', len(E1)); new = E1[~ov(E1, E0)]; print('増える事例', len(new)); print(new.to_string(index=False)); m = E1[ov(E1, E0) & ~E1.start.isin(E0.start) | ov(E1, E0) & ~E1.end.isin(E0.end)]; print('期間が延びる事例', len(m))
n = pd.Series(w(X.start)).value_counts().sort_index(); print('300事例の冬ごとの数', n.to_dict()); print('移設後の事例', int((X.start >= T0).sum()), '/', len(X)); s = pd.DataFrame(dict(cho=f.sea_cho, low=np.where(post, low, f.sea_cho))).groupby(np.where(P.index.month >= 11, P.index.year, P.index.year - 1)).sum(); print(s.T.to_string())
