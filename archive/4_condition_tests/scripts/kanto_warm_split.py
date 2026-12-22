"""高温域が銚子側と東京湾側の2つに分かれている度合い(間の冷え込み)を観測値だけで測り、ユーザーの判定と比べる(試し)。
間の冷え込み [℃] = min(銚子の気温, 東京湾側の平均) − 間の地点の平均。東京湾側 = 東京・羽田・江戸川臨海・千葉、間 = 佐倉・成田・香取(ある地点だけ)。事例の値 = 期間の中央値。
使い方: python3 kanto_warm_split.py <hourly.pkl> <data>   出力: <data>/warm_split.csv"""
import sys, pickle
import numpy as np, pandas as pd
from kanto_profile_eval import truth
A = pickle.load(open(sys.argv[1], 'rb')); D = sys.argv[2]; T = truth(D)
g = lambda n: A[n].temp[~A[n].index.duplicated()]; B = [n for n in ('東京', '羽田', '江戸川臨海', '千葉') if n in A]; M = [n for n in ('佐倉', '成田', '香取') if n in A]; print(B, M)
bay, mid, cho = pd.concat([g(n) for n in B], axis=1).mean(axis=1), pd.concat([g(n) for n in M], axis=1).mean(axis=1), g('銚子')
F = pd.DataFrame(dict(gap=np.minimum(bay, cho) - mid, bay_mid=bay - mid, cho_mid=cho - mid)); P = pd.read_csv(f'{D}/profile_hourly.csv.gz', index_col=0, parse_dates=True); F['kat_mean'] = P[[f'kat_v{z}' for z in range(600, 1501, 300)]].mean(axis=1)
ev = lambda Q: pd.DataFrame([F[a:b].median() for a, b in zip(Q.start, Q.end)], index=Q.event).round(2)
E = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); X = ev(E); KS = pd.read_csv(f'{D}/kashima_events.csv').no
J = {85: '○', 91: '○', 160: '○', 108: '○', 127: '△', 174: '△', 183: '△', 30: '×', 168: '×', 270: '×'}; X['ks'] = X.index.isin(KS); X['judge'] = X.index.map(J); X.to_csv(f'{D}/warm_split.csv')
G = {'局地20': ev(T['局地20']), '違う10': ev(T['違う10']), '総観15': ev(T['総観15']), '鹿島灘55': X[X.ks], '他': X[~X.ks]}
print(pd.DataFrame({k: v.gap.describe()[['25%', '50%', '75%', 'max']] for k, v in G.items()}).round(1)); print(X.loc[list(J)].to_string())
print('gap を超える割合'); print(pd.DataFrame({k: [(v.gap > c).mean() for c in (1, 2, 3, 4)] for k, v in G.items()}, index=(1, 2, 3, 4)).round(2))
