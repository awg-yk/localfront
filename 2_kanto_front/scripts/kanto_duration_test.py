"""続く時間の下限を変えたときの事例の数(試し、2026-12-27、ユーザーの質問: 3・4・6時間だときりがよい)。ほかは採用した条件(海からの風 5 m/s、線 50 km、1時間の途切れは可、期間中に一度でも 5 ℃、総観規模の前線の形を外す)。人の判断で外す前の数。
使い方: python3 kanto_duration_test.py <data>"""
import sys; D = sys.argv[1]; sys.argv = ['x', '', '', '', '', 'D']
import numpy as np, pandas as pd
import kanto_profile_runs as PR, kanto_profile_events as PE
from kanto_profile_eval import truth, hit, events
f = PR.flags(D); I = f.index; w = (f.sea_cho | f.sea_tat).values; R = pd.read_csv(f'{D}/pair5_lines.csv.gz', parse_dates=['t']); R = R[R.k == 1]; c = R.groupby('t').c1.max().reindex(I); q = R.sort_values('len').groupby('t')[['dv', 'de', 'lat', 'lon']].last().reindex(I); g = (f.dep >= PE.COLD_H).astype(float).where(f.dep.notna()); X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); T = truth(D); o = []; prev = None
ov = lambda E, q: np.array([bool(((q.start <= b) & (q.end >= a)).any()) for a, b in zip(E.start, E.end)], bool)
for h in (12, 8, 6, 5, 4, 3, 2, 1):
    E = events(w & np.asarray(I.isin(R.t)), I, h); k = np.array([not (g[a:b].mean() >= PE.COLD_SHARE and not q.de[a:b].median() > q.dv[a:b].median() and f.turn[a:b].mean() <= -PE.TURN) for a, b in zip(E.start, E.end)], bool); E = E[k].reset_index(drop=True); m5 = np.array([c[a:b].max() >= 5 for a, b in zip(E.start, E.end)]); E = E[m5].reset_index(drop=True); L = (E.end - E.start) / pd.Timedelta('1h') + 1; new = E[L < 6]; night = lambda e: np.mean([all(t.hour >= 17 or t.hour <= 9 for t in pd.date_range(a, b, freq='h')) for a, b in zip(e.start, e.end)]) if len(e) else np.nan; east = lambda e: np.mean([q.lon[a:b].median() > 140.3 for a, b in zip(e.start, e.end)]) if len(e) else np.nan
    o.append(dict(時間=h, 事例=len(E), **{'6時間未満': len(new)}, 新しいうち今の316の前後6時間以内=int(sum(((X.start - pd.Timedelta('6h') <= b) & (X.end + pd.Timedelta('6h') >= a)).any() for a, b in zip(new.start, new.end))), 局地20=hit(E, T['局地20']), 違う10=hit(E, T['違う10']), 日違う7=hit(E, T['日:違う']), 総観15=hit(E, T['総観15']), CAD85=hit(E, T['CAD85']), 時間の中央値=L.median(), 夜だけ=round(night(new), 2) if len(new) else round(night(E), 2), 海岸東=round(east(new), 2) if len(new) else round(east(E), 2), 緯度=round(np.nanmedian([q.lat[a:b].median() for a, b in zip(E.start, E.end)]), 2), 速度計算可=int((L >= 4).sum())))
pd.options.display.width = 260; pd.options.display.max_columns = 30; print(pd.DataFrame(o).to_string(index=False))
