"""②(隣どうしの2地点で 5 ℃以上)が何時間続くかと、「6時間以上続く」を条件にしたときに残る事例(試し、2026-12-27、ユーザーの提案)。
any = 関東のどこかの組(今の②)、line = 不連続線をはさむ組(ビューアの棒グラフ)。続く時間は、ほかの条件と同じく1時間の途切れを許す。
使い方: python3 kanto_five_hours_test.py <data>"""
import sys; D = sys.argv[1]; sys.argv = ['x', '', '', '', '', 'D']
import numpy as np, pandas as pd
import kanto_profile_runs as PR
from kanto_profile_eval import events
f = PR.flags(D); I = f.index; w = (f.sea_cho | f.sea_tat).values
R = pd.read_csv(f'{D}/pair5_lines.csv.gz', parse_dates=['t']); R = R[R.k == 1]; g = R.groupby('t'); line = np.asarray(I.isin(R.t)); base = w & line
S = {'any': pd.read_csv(f'{D}/pair5_any.csv.gz', parse_dates=['t']).set_index('t')['dt'].reindex(I), 'line': g.c1.max().reindex(I)}
X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); X = X[X.excluded.isna()].sort_values('event').reset_index(drop=True); one = pd.Timedelta('1h'); lab = X.label.fillna('')
X['dur'] = ((X.end - X.start) / one).astype(int) + 1; good = lab.str.contains('局地前線|CAD') & ~lab.str.contains('判断できない|微妙')
def run(ok, a, b):   # 期間の中で、1時間の途切れを許して続く一番長い時間
    v = ok[a:b].values; best = 0
    i = np.flatnonzero(v)
    if not len(i): return 0
    s = i[0]; p = s
    for k in i[1:]:
        if k - p > 2: best = max(best, p - s + 1); s = k
        p = k
    return max(best, p - s + 1)
for n, s in S.items():
    ok = pd.Series(base & (s >= 5).values, I); X[f'n_{n}'] = [int(ok[a:b].sum()) for a, b in zip(X.start, X.end)]; X[f'r_{n}'] = [run(ok, a, b) for a, b in zip(X.start, X.end)]
print('事例', len(X), '確認済みの局地前線', good.sum(), '期間の中央値', X.dur.median(), '期間6〜7時間', (X.dur <= 7).sum())
for n in S:
    print(f'== {n}  続く時間の分布', np.histogram(X[f'r_{n}'], [0, 1, 2, 3, 4, 5, 6, 9, 12, 99])[0].tolist())
    for h in (1, 2, 3, 4, 5, 6):
        k = X[f'r_{n}'] >= h; print(f'  {h}時間以上続く: 残る {k.sum()}  外れる {(~k).sum()}  確認済み {int((good & k).sum())}/{good.sum()}  CAD {int((k & X.cad).sum())}/{int(X.cad.sum())}', ' 期間の割合の中央値', round((X[f'n_{n}'] / X.dur)[k].median(), 2))
    q = X[X[f'r_{n}'] < 6]; print('  6時間未満 確認済み:', [(int(e), int(r), int(d)) for e, r, d in zip(q.event[good], q[f'r_{n}'][good], q.dur[good])])
C = pd.read_csv(f'{D}/paper_cases.csv')
for r in C.itertuples():
    a = pd.Timestamp(r.期間.split('〜')[0].replace('時', ':00')); b = pd.Timestamp(r.期間[:4] + '-' + r.期間.split('〜')[1].replace('時', ':00')); q = X[(X.start <= b) & (X.end >= a)]
    if len(q): print(r.論文, r.期間, q[['event', 'dur', 'r_any', 'r_line']].values.tolist())
k = X.r_line >= 6
for c in ('G', 'len', 'dur'): print(c, '残る', round(X[c][k].median(), 1), '外れる', round(X[c][~k].median(), 1))
m = X.start.dt.month; print('月 残る割合(line)', (k.groupby(m).mean() * 100).round().to_dict()); X[['event', 'start', 'end', 'dur', 'n_any', 'r_any', 'n_line', 'r_line']].to_csv(f'{D}/five_hours.csv', index=False)
