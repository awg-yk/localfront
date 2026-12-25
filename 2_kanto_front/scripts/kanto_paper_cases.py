"""論文に日付のある関東の局地前線・CAD の事例(11〜3月、1990年以降)を、今の条件で拾えているかの答え合わせ(2026-12-25、ユーザーの質問)。
期間は、論文の本文・図で前線があると書かれた時刻(日本時)。幅は論文の書き方に合わせただけで、検出の結果を見て決めていない。
検出: longterm_events.csv(1990/91〜、54地点前後、総観規模の前線を外す前)と、採用した300事例(event_list.csv)。
出力: <data>/paper_cases.csv と画面。使い方: python3 kanto_paper_cases.py <data> <viewer> <kanto_longterm_lines.py の出力の頭>"""
import sys, json
import numpy as np, pandas as pd
D, VW, LG = sys.argv[1:4]
C = [('Yoshikado ほか (1994)', '1990-12-14 06', '1990-12-14 18', '局地前線'), ('中田 (1995)', '1993-12-01 06', '1993-12-01 15', '局地前線'),
     ('Seino ほか (2003)', '1994-12-08 22', '1994-12-09 18', '局地前線'), ('Yoshikado (1998)、Seino ほか (2003)', '1996-12-04 18', '1996-12-05 14', '局地前線'),
     ('菅原ほか (2008)', '2003-12-19 08', '2003-12-19 18', '局地前線'), ('Hara ほか (2013)', '2013-01-14 00', '2013-01-14 23', 'CAD・大雪'),
     ('荒木 (2015)', '2014-02-08 06', '2014-02-08 18', 'CAD・大雪'), ('Honda ほか (2016)、Suzuki ほか (2021)', '2014-02-14 12', '2014-02-15 09', 'CAD・大雪'),
     ('Suzuki ほか (2021) 2', '2017-02-23 00', '2017-02-23 12', '局地前線'), ('Suzuki ほか (2021) 1', '2018-03-09 00', '2018-03-09 09', '局地前線'),
     ('Suzuki ほか (2021) 3', '2019-02-03 21', '2019-02-04 09', '局地前線'), ('岡 (2026) 図1', '2023-12-15 00', '2023-12-15 23', '局地前線'),
     ('岡 (2026) 事例1', '2025-03-21 18', '2025-03-22 09', '局地前線'), ('岡 (2026) 事例2', '2025-03-25 18', '2025-03-26 12', '局地前線'), ('岡 (2026) 事例3', '2025-03-27 18', '2025-03-28 12', '局地前線'),
     ('Yoshikado ほか (1994) 3', '1991-11-27 00', '1991-11-27 23', '局地前線なし')]
E = pd.read_csv(f'{D}/longterm_events.csv', parse_dates=['start', 'end']); M = [e for e in json.load(open(f'{VW}/events.json'))['events'] if 1 <= e['id'] <= 300]
V = pd.DataFrame(dict(no=[e['id'] for e in M], start=pd.to_datetime([e['start'] for e in M]), dur=[e['dur'] for e in M])); V['end'] = V.start + pd.to_timedelta(V.dur - 1, unit='h')
s = pd.read_csv(f'{LG}_sea.csv.gz', index_col=0, parse_dates=True); R = pd.read_csv(f'{LG}_runs.csv.gz', parse_dates=['t']); f = lambda x: '、'.join(f'{a:%m/%d %H}〜{b:%m/%d %H}時' for a, b in zip(x.start, x.end)); o = []
for n, a, b, k in C:
    a, b = pd.Timestamp(a + ':00'), pd.Timestamp(b + ':00'); x = E[(E.start <= b) & (E.end >= a)]; v = V[(V.start <= b) & (V.end >= a)]; q = s[a:b]; r = R[(R.t >= a) & (R.t <= b)]; L = r.groupby('t').len.max(); on = q.index[q.max(axis=1) > 0]
    o.append(dict(論文=n, 期間=f'{a:%Y-%m-%d %H}時〜{b:%m-%d %H}時', 種類=k, 検出=f(x), 採用した事例='、'.join(f'No.{i.no}({i.start:%m/%d %H}時〜{i.dur}時間)' for i in v.itertuples()), 期間の時間=len(q), 銚子の風=int(q.cho.sum()), 館山の風=int(q.tat.sum()), 線が50km以上=int((L >= 50).sum()), 風も線もある=int((L.reindex(on, fill_value=0) >= 50).sum())))
o = pd.DataFrame(o); o.to_csv(f'{D}/paper_cases.csv', index=False); pd.options.display.width = 260; print(o.to_string())
