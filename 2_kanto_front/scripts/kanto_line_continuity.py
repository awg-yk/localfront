"""事例ごとに、前線の線がどれくらい飛び飛びかを測り、ウィンドプロファイラの風のふつうの事例からのずれ、ユーザーの判定と比べる。
線 = 条件を満たした線だけ(kanto_profile_events.py の front_lines。前線形成関数の線が50 km以上。海岸まで延ばした部分は使わない)。0.05°の格子の集まりとして扱う。
  split … 同じ時刻に、20 km を超えて離れた2つ以上の線に分かれている時刻の割合
  jump  … 次の時刻の線の格子のうち、前の時刻の線のどこからも 25 km を超えて離れている割合(事例の平均)
  gap   … 期間の中で線がない時刻の割合
  score … 3つの平均(0 = ずっと1本でつながる、1 = 完全に飛び飛び)
  wdev_* … 地点ごとの上空300〜1500 m の風(期間の中央値)が、300事例の中央値からどれだけずれているか(風ベクトルの差の平均、m/s)
出力: <data>/line_continuity.csv   使い方: python3 kanto_line_continuity.py <data>
"""
import sys
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr, mannwhitneyu
import kanto_grid as K
from kanto_profile_events import front_lines
D = sys.argv[1]; t, off, cells, sel = front_lines(D)
XY = np.c_[K.GX.ravel(), K.GY.ravel()]; X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); out = []


def groups(c, d=20.):
    """線のかたまりの数: 最も近い格子どうしが d km 以内の線は1つにまとめる"""
    n = len(c); g = list(range(n))
    for i in range(n):
        for j in range(i):
            if cKDTree(c[i]).query(c[j])[0].min() <= d: g = [g[j] if x == g[i] else x for x in g]
    return len(set(g))


for r in X.itertuples():
    H = pd.date_range(r.start, r.end, freq='h'); C = []
    for h in H: C.append([XY[cells[off[q]:off[q + 1]]] for q in sel[t == h.value]])
    has = [bool(c) for c in C]; ng = [groups(c) for c in C if c]; U = [np.concatenate(c) for c in C if c]
    J = [(cKDTree(a).query(b)[0] > 25).mean() for a, b in zip(U[:-1], U[1:])]
    out.append(dict(event=r.event, start=r.start, end=r.end, hours=len(H), split=np.mean([n > 1 for n in ng]), jump=np.mean(J), gap=1 - np.mean(has), maxjump=max(J), label=r.label, excluded=r.excluded))
O = pd.DataFrame(out); O['score'] = O[['split', 'jump', 'gap']].mean(axis=1)
PH = pd.read_csv(f'{D}/profile_hourly.csv.gz', index_col=0, parse_dates=True); P = pd.DataFrame([dict(event=r.event, station=st, z=z, u=PH[f'{k}_u{z}'][r.start:r.end].median(), v=PH[f'{k}_v{z}'][r.start:r.end].median()) for r in X.itertuples() for k, st in (('kat', 'katsuura'), ('kum', 'kumagaya')) for z in range(300, 1501, 300)]).dropna(); keep = O[O.excluded.isna()].event
for s, g in P.groupby('station'):
    m = g[g.event.isin(keep)].groupby('z')[['u', 'v']].median(); q = g.join(m, on='z', rsuffix='0'); q['d'] = np.hypot(q.u - q.u0, q.v - q.v0); O[f'wdev_{s}'] = O.event.map(q.groupby('event').d.mean())
    O[f'u_{s}'] = O.event.map(g.groupby('event').u.mean()); O[f'v_{s}'] = O.event.map(g.groupby('event').v.mean())
O.round(3).to_csv(f'{D}/line_continuity.csv', index=False); A = O[O.excluded.isna()]
print('300事例の分布'); print(A[['split', 'jump', 'gap', 'score']].describe().round(2).to_string())
print('\nユーザーの判定ごと(中央値)'); O['grp'] = O.label.fillna('未確認') + np.where(O.excluded.notna(), '(外した)', ''); print(O.groupby('grp')[['split', 'jump', 'gap', 'score']].median().assign(n=O.groupby('grp').size()).round(2).to_string())
a = O[O.label.isin(['局地前線だけ', '総観規模の前線の影響を受けた局地前線'])]; 
for nm in ('局地前線ではない', '総観規模の前線'): b = O[O.label == nm]; print(nm, {k: round(mannwhitneyu(a[k], b[k]).pvalue, 3) for k in ('split', 'jump', 'gap', 'score')})
print('\n300事例での順位相関(飛び飛びの度合い vs 風)'); 
for k in ('split', 'jump', 'gap', 'score'): print(k, {c: '%.2f(p=%.3f)' % spearmanr(A[k], A[c], nan_policy='omit') for c in A.columns if c.startswith(('wdev_', 'v_', 'u_'))})
hi = A.score >= A.score.quantile(.75); print('\n上位1/4(飛び飛び、score>=%.2f) とそれ以外の中央値' % A.score.quantile(.75)); print(A.groupby(hi)[[c for c in A.columns if c.startswith(('wdev_', 'v_', 'u_'))] + ['hours']].median().T.round(1).to_string())
print(A.sort_values('score', ascending=False).head(25)[['event', 'start', 'hours', 'split', 'jump', 'gap', 'score', 'v_katsuura', 'v_kumagaya', 'wdev_katsuura', 'label']].round(2).to_string(index=False))
