"""条件①(勝浦の上空600〜1500 m の南風)を「どこかで」から「層の平均」「すべての高さで」に変えたときの、事例数と答え合わせの比べ(試し)。
②③・傾度・長さ・風の差・6時間・抜け40%・除く期間は kanto_profile_events.py と同じ。鹿島灘55 = kashima_events.csv(線がほぼ鹿島灘の海岸だけ)、10事例 = その中で最初に見る事例。
使い方: python3 kanto_profile_tune.py <data>   出力: <data>/profile_tune.csv"""
import sys
import numpy as np, pandas as pd
from kanto_profile_runs import flags
from kanto_profile_eval import truth, events
from kanto_profile_events import GAP, MISS_MAX, missing, front_lines
D = sys.argv[1]; f = flags(D); P = pd.read_csv(f'{D}/profile_hourly.csv.gz', index_col=0, parse_dates=True).reindex(f.index); T = truth(D); m = missing(D)
line = f.index.isin(pd.to_datetime(np.unique(front_lines(D)[0]))) & ~((f.index >= GAP[0]) & (f.index <= GAP[1]))
A = P[[f'kat_v{z}' for z in range(600, 1501, 300)]]; ge = lambda s, a: (s >= a) | s.isna()
N = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); KS = pd.read_csv(f'{D}/kashima_events.csv'); k = N.event.isin(KS.no); pk = N[N.event.isin(KS.no[KS.pick])]
inn = lambda q: q[~((q.start >= GAP[0]) & (q.start <= GAP[1]))]; inside = lambda E, Q: [bool(((E.start <= b) & (E.end >= a)).any()) for a, b in zip(Q.start, Q.end)]
opt = {'どこかで >=3(今)': ge(A.max(axis=1), 3)}
for a in (1, 2, 3, 4, 5, 6, 7, 8): opt[f'平均 >={a}'] = ge(A.mean(axis=1), a)
for a in (0, 1, 2, 3, 4, 5): opt[f'すべての高さで >={a}'] = ge(A.min(axis=1), a)
for a in (5, 7, 9): opt[f'どこかで >={a}'] = ge(A.max(axis=1), a)
O = []
for n, c in opt.items():
    E = events((c & ge(f.kum, 1) & ~(f.sfc >= 1)).values & line, f.index, 6); E['miss'] = [m[a:b].mean() for a, b in zip(E.start, E.end)]; E = E[~(E.miss > MISS_MAX)]
    r = {'条件①': n, '事例': len(E)}
    for q in ('局地20', '違う10', '総観15', 'CAD85', '日:前線', '日:違う'): v = inn(T[q]); r[q] = f'{sum(inside(E, v))}/{len(v)}'
    r['鹿島灘55'] = sum(inside(E, N[k])); r['他204'] = sum(inside(E, N[~k & N.excluded.isna()])); r['残る10事例'] = ' '.join(str(e) for e, h in zip(pk.event, inside(E, pk)) if h); r['落ちる局地'] = ' '.join(str(e) for e, h in zip(inn(T['局地20']).event, inside(E, inn(T['局地20']))) if not h); O.append(r)
O = pd.DataFrame(O); O.to_csv(f'{D}/profile_tune.csv', index=False); pd.options.display.width = 260; print(O.to_string(index=False))
