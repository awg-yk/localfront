"""条件①(勝浦600〜1500 m の平均の南風の下限)と、間の冷え込み(kanto_warm_split.py の gap、事例の中央値)の上限を組み合わせた比べ(試し)。
使い方: python3 kanto_profile_tune2.py <hourly.pkl> <data>   出力: <data>/profile_tune2.csv"""
import sys, pickle
import numpy as np, pandas as pd
from kanto_profile_runs import flags
from kanto_profile_eval import truth, events
from kanto_profile_events import GAP, MISS_MAX, missing, front_lines
H = pickle.load(open(sys.argv[1], 'rb')); D = sys.argv[2]; f = flags(D); P = pd.read_csv(f'{D}/profile_hourly.csv.gz', index_col=0, parse_dates=True).reindex(f.index); T = truth(D); m = missing(D)
g = lambda n: H[n].temp[~H[n].index.duplicated()]; mean = lambda L: pd.concat([g(n) for n in L], axis=1).mean(axis=1)
gap = (np.minimum(mean(['東京', '羽田', '江戸川臨海', '千葉']), g('銚子')) - mean(['佐倉', '成田', '香取'])).reindex(f.index)
line = f.index.isin(pd.to_datetime(np.unique(front_lines(D)[0]))) & ~((f.index >= GAP[0]) & (f.index <= GAP[1])); A = P[[f'kat_v{z}' for z in range(600, 1501, 300)]]; ge = lambda s, a: (s >= a) | s.isna()
N = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); k = N.event.isin(pd.read_csv(f'{D}/kashima_events.csv').no)
J = {'○': (85, 91, 160, 108), '△': (127, 174, 183), '×': (30, 168, 270)}; inn = lambda q: q[~((q.start >= GAP[0]) & (q.start <= GAP[1]))]; inside = lambda E, Q: [bool(((E.start <= b) & (E.end >= a)).any()) for a, b in zip(Q.start, Q.end)]
O = []
for a in ('今', 1, 2, 3):
    c = ge(A.max(axis=1), 3) if a == '今' else ge(A.mean(axis=1), a)
    E0 = events((c & ge(f.kum, 1) & ~(f.sfc >= 1)).values & line, f.index, 6); E0['miss'] = [m[x:y].mean() for x, y in zip(E0.start, E0.end)]; E0['gap'] = [gap[x:y].median() for x, y in zip(E0.start, E0.end)]; E0 = E0[~(E0.miss > MISS_MAX)]
    for q in (None, 4, 3.5, 3, 2.5, 2):
        E = E0 if q is None else E0[~(E0.gap > q)]; r = {'①平均>=': a, '冷え込み<=': q or 'なし', '事例': len(E)}
        for n in ('局地20', '違う10', '総観15', 'CAD85', '日:前線', '日:違う'): v = inn(T[n]); r[n] = f'{sum(inside(E, v))}/{len(v)}'
        r['鹿島灘55'] = sum(inside(E, N[k])); r['他204'] = sum(inside(E, N[~k & N.excluded.isna()]))
        for s, L in J.items(): Q = N[N.event.isin(L)]; r[s] = ' '.join(str(e) for e, h in zip(Q.event, inside(E, Q)) if h) or '-'
        O.append(r)
O = pd.DataFrame(O); O.to_csv(f'{D}/profile_tune2.csv', index=False); pd.options.display.width = 250; print(O.to_string(index=False))
