"""上下の風の形(①②③)とアメダスの条件の組み合わせを、目で判定した事例・日付と答え合わせする。
答え: 局地前線と判定した20事例、局地前線ではない10事例、総観規模の前線15事例(synoptic_judged.csv)、2023/24冬の日付の判定(前線12日、前線でない7日。front_event_labels.csv)、よい CAD 5事例。
使い方: python3 kanto_profile_eval.py <data>"""
import sys, itertools
import numpy as np, pandas as pd
from kanto_grid_cells import event_spans
from kanto_profile_runs import flags


def truth(D):
    X = pd.read_csv(f'{D}/events_226_judged.csv', parse_dates=['start', 'end']); g = X.label.map({'局地前線だけ': '局地', '総観規模の前線の影響を受けた局地前線': '局地', '総観規模の前線': '総観', '局地前線ではない': '違う'}); L = pd.read_csv(f'{D}/front_event_labels.csv')
    C = pd.read_csv(f'{D}/cad_ohara_events.csv'); C = C.assign(start=pd.to_datetime(C.start, format='%Y-%m-%d %H'), end=pd.to_datetime(C.end, format='%Y-%m-%d %H')); d = pd.to_datetime(L.date.str[:10]); day = pd.DataFrame(dict(start=d, end=d + pd.Timedelta('23h'), g=L.label)); day = day[~L.date.str.contains('night')]
    return {'局地20': X[g == '局地'], '違う10': X[g == '違う'], '総観15': X[g == '総観'], '日:前線': day[day.g == 'front'], '日:違う': day[day.g == 'not_front'], 'CADよい5': C.iloc[[n - 1001 for n in (1023, 1028, 1039, 1079, 1084)]], 'CAD85': C, '今の180': X[X.excluded.isna()]}


def hit(E, Q): return sum(bool(((E.start <= b) & (E.end >= a)).any()) for a, b in zip(Q.start, Q.end))


def events(on, idx, dur):
    s = event_spans(pd.Series(on, index=idx), min_h=dur); return pd.DataFrame(s, columns=['start', 'end'])


if __name__ == '__main__':
    D = sys.argv[1]; T = truth(D); f = flags(D); R = pd.read_csv(f'{D}/profile_runs.csv.gz', parse_dates=['t']); print({k: len(v) for k, v in T.items()}); rows = []
    R50 = {p: R[(R.pct == p) & (R.len >= 50)] for p in (10, 20, 30, 40)}; PC = {'基本(①3 ②1 ③1)': (f.kat >= 3) & (f.kum >= 1) & (f.sfc < 1), '強め(①5 ②0.5 ③3)': (f.kat >= 5) & (f.kum >= 3) & (f.sfc < .5), '強め+熊谷300-600m北風': (f.kat >= 5) & (f.kum >= 3) & (f.sfc < .5) & (f.kum_low < 0)}
    for (pn, pc), p, w, dur in itertools.product(PC.items(), (10, 20, 30, 40), (None, 0, 1, 2), (3, 6)):
        r = R50[p]
        if w is not None: r = r[(r.dv >= w) | (r.de >= w)] if w > 0 else r[r.conv > 0]
        on = pc.values & f.index.isin(r.t); E = events(on, f.index, dur); rows.append(dict(風=pn, 傾度=f'上位{p}%', 風差={None: 'なし', 0: '収束>0'}.get(w, f'>={w}'), 時間=dur, 事例=len(E), **{k: hit(E, v) for k, v in T.items()}))
    O = pd.DataFrame(rows); O.to_csv(f'{D}/profile_eval.csv', index=False); pd.set_option('display.width', 250); print(O[O.時間 == 6].to_string(index=False)); print(O[O.時間 == 3].to_string(index=False))
