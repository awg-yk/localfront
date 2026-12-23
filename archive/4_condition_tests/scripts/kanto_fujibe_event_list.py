"""藤部 (1992・1990) の海からの風 + 前線形成関数の線で、局地前線の事例の一覧を作る(試し。2026-12-23、ユーザーの案)。
時刻の条件: 海からの風(銚子が北北東〜南西で 5 m/s 以上(1992 の東北東〜南西に、1990 の NE レジーム = 北北東〜東北東 を足した)、または 館山が東〜西南西で 5 m/s 以上)があり、前線形成関数の線(kanto_front_line.py。南か東の型の風の変わり方をするもの)がある。
事例: 6時間以上(1時間の切れ目はつなぐ)。総観規模の前線の形(熊谷の寒気の層が 600 m 以上の時刻が半分以上で、上空へ風が反時計回りに 30° 以上回る。CAD型を除く)は除く。熊谷の上空の観測がない事例は除かない。
出力 <out>: speed_spans.csv(event, start, end, ty。番号は、1992 の風だけで選んだ249事例 fujibe_events_1992.csv の番号を期間の重なりで引き継ぎ、新しいものは 2250 から)、fujibe_events.csv(kind = 新しい / 今と重なる / 前に外した、now = 今の条件の事例の番号)、fujibe_lost.csv(今の一覧から消える事例の番号)
使い方(2_kanto_front/scripts で): PYTHONPATH=. python3 <このファイル> <hourly.pkl> <data> <全時刻の線 lines_all.csv.gz> <out> <fujibe_events_1992.csv>"""
import sys, pickle
import numpy as np, pandas as pd
import kanto_profile_events as PE
from kanto_profile_runs import flags
from kanto_profile_eval import events
A = pickle.load(open(sys.argv[1], 'rb')); D, LN, O, OLD = sys.argv[2:6]; f = flags(D); I = f.index; g = lambda n: A[n][~A[n].index.duplicated()].reindex(I); C, T = g('銚子'), g('館山')
R = pd.read_csv(LN, parse_dates=['t']); R = R[np.logical_or.reduce([PE.LINE[k](R) for k in PE.LINE])]; rng = lambda w, a, b: ((w - a) % 360) <= ((b - a) % 360)
inf = (((C.ws >= 5) & rng(C.wd, 22.5, 225)) | ((T.ws >= 5) & rng(T.wd, 90, 247.5))).values; E = events(inf & I.isin(R.t), I, 6)
# 総観規模の前線の形。風の変わり方 dv・de は、全時刻の線から毎時の一番長い線を使う
q = R.sort_values('len').groupby('t')[['dv', 'de']].last().reindex(I); h = (f.dep >= PE.COLD_H).astype(float).where(f.dep.notna()); syn = np.array([bool(h[a:b].mean() >= PE.COLD_SHARE and not q.de[a:b].median() > q.dv[a:b].median() and f.turn[a:b].mean() <= -PE.TURN) for a, b in zip(E.start, E.end)])
print('検出', len(E), ' 総観規模の前線の形', syn.sum()); E = E[~syn].sort_values('start').reset_index(drop=True)
X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); now, bad = X[X.excluded.isna()], X[X.excluded.notna()]; near = lambda a, b, G: G[(G.start <= b) & (G.end >= a)]
P = pd.read_csv(OLD, parse_dates=['start', 'end']); no = {}
for _, i, k in sorted(((min(e.end, p.end) - max(e.start, p.start), e.Index, p.event) for e in E.itertuples() for p in P.itertuples() if e.start <= p.end and e.end >= p.start), key=lambda x: (-x[0], x[1])):
    if i not in no and k not in no.values(): no[i] = k
new = [i for i in E.index if i not in no]; no.update({i: 2250 + k for k, i in enumerate(new)}); E.insert(0, 'event', [no[i] for i in E.index]); print('番号を引き継いだ', len(E) - len(new), '新しい番号', len(new)); E['now'] = [';'.join(map(str, near(a, b, now).event)) for a, b in zip(E.start, E.end)]; B = [near(a, b, bad) for a, b in zip(E.start, E.end)]; E['why'] = [';'.join(f'No.{r.event} {r.excluded}' for r in x.itertuples()) for x in B]
E['label'] = [';'.join(f'No.{r.event} {r.label}' for r in near(a, b, now).itertuples() if isinstance(r.label, str)) for a, b in zip(E.start, E.end)]
E['kind'] = np.where(E.now != '', '今と重なる', np.where(E.why != '', '前に外した', '新しい')); E['ty'] = '南東'; E[['event', 'start', 'end', 'ty']].to_csv(f'{O}/speed_spans.csv', index=False); E.to_csv(f'{O}/fujibe_events.csv', index=False)
lost = now[[not len(near(a, b, E)) for a, b in zip(now.start, now.end)]]; lost.to_csv(f'{O}/fujibe_lost.csv', index=False); print('事例', len(E), E.kind.value_counts().to_dict(), ' 消える', len(lost), ' 上空の観測なし', int(sum(f.dep[a:b].notna().sum() == 0 for a, b in zip(E.start, E.end))))
