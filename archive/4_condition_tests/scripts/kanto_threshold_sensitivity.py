"""試し(2026-12-25、ユーザーの質問「数字を変えたらどうなるか」)の2: 海からの風の下限(3〜6 m/s)、温度傾度(上位10〜40%)、前線形成関数の下限(0.5〜2)を変えたときの事例。長さ50 km・6時間は固定(ユーザーの指定)。総観規模の前線の形は外す。人の判断で外す前の数。
使い方(2_kanto_front/scripts で): PYTHONPATH=. python3 <このファイル> <data> <lines.csv.gz(kanto_threshold_lines.py の出力)> <出力 csv>"""
import sys, os
sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
import kanto_front_line as FL, kanto_profile_events as PE, kanto_profile_runs as PR
from kanto_profile_eval import truth, hit, events
D, LP, OUT = sys.argv[1:4]; P = pd.read_csv(f'{D}/profile_hourly.csv.gz', index_col=0, parse_dates=True); f = PR.flags_of(P); I = f.index; T = truth(D)
L = pd.read_csv(LP, parse_dates=['t']); L = L[(L.len >= 50) & FL.is_line(L)]; X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); now = X[X.excluded.isna()]; bad = X[X.excluded.notna()]
G = pd.read_csv('../data/trial/event_exclusions_275.csv', parse_dates=['start', 'end']); l = G.label.fillna(''); good = G[G.excluded.isna() & l.str.contains('局地前線に見える|^局地前線\\(|^局地前線だけ|^CAD|暖域内の局地前線\\(|による局地前線|影響を受けた局地前線')]
ov = lambda E, q: np.array([bool(((q.start <= b) & (q.end >= a)).any()) for a, b in zip(E.start, E.end)], bool); SW = {}
for v in (3, 4, 5, 6, 7): PR.SEA = v; SW[v] = (PR.sea_wind(P, 'cho'), PR.sea_wind(P, 'tat'))


def det(v, p, fm):
    R = L[(L.pct == p) & (L.fm == fm)]; w = (SW[v][0] | SW[v][1]).values; E = events(w & np.asarray(I.isin(R.t)), I, 6); q = R.sort_values('len').groupby('t')[['dv', 'de']].last().reindex(I); g = (f.dep >= PE.COLD_H).astype(float).where(f.dep.notna()); k = []
    for a, b in zip(E.start, E.end): k.append(not (g[a:b].mean() >= PE.COLD_SHARE and not q.de[a:b].median() > q.dv[a:b].median() and f.turn[a:b].mean() <= -PE.TURN))
    E = E[np.array(k, bool)].reset_index(drop=True); z = R.groupby('t')[['lat', 'lon', 'G']].median().reindex(I); return E, z


def row(v, p, fm):
    E, z = det(v, p, fm); C = T['CAD85']; h = ((E.end - E.start) / pd.Timedelta('1h') + 1); new = E[~ov(E, X)]; m = lambda s, c: np.array([z[c][a:b].median() for a, b in zip(s.start, s.end)]); u = lambda s: np.array([max(P.cho_ws[a:b].median(), P.tat_ws[a:b].median()) for a, b in zip(s.start, s.end)])
    return dict(風=v, 傾度=p, FF=fm, 事例=len(E), 今の300が残る=int(ov(now, E).sum()), 新しい=len(new), 確認済み=hit(E, good), 局地20=hit(E, T['局地20']), 違う10=hit(E, T['違う10']), 総観15=hit(E, T['総観15']), 日前線=hit(E, T['日:前線']), 日違う=hit(E, T['日:違う']), CAD85=hit(E, C), CADよい5=hit(E, T['CADよい5']), 外した16=hit(E, bad), 継続の中央値=h.median(), 海岸東の線=round(float((m(E, 'lon') >= 140.3).mean()), 2), 緯度=round(float(np.nanmedian(m(E, 'lat'))), 2), 新しい事例の傾度=round(float(np.nanmedian(m(new, 'G'))), 1) if len(new) else np.nan, 新しい夜始まり=round(float((new.start.dt.hour.isin([18, 19, 20, 21, 22, 23, 0, 1, 2, 3])).mean()), 2) if len(new) else np.nan)


B = det(5, 20, 1.0)[0]; print('今の条件の再現', len(B), '一致', len(B.merge(X[['start', 'end']], on=['start', 'end'])))
S = [(v, 20, 1.0) for v in (3, 4, 5, 6, 7)] + [(5, p, 1.0) for p in (10, 15, 20, 25, 30, 40)] + [(5, 20, x) for x in (.5, 1., 1.5, 2.)] + [(3, 30, 1.0), (4, 30, 1.0), (3, 40, 1.0), (4, 15, 1.0), (4, 10, 1.0), (3, 10, 1.0), (4, 25, 1.0), (3, 15, 1.0), (6, 30, 1.0)]
O = pd.DataFrame([row(*s) for s in S]); O.to_csv(OUT, index=False); pd.options.display.width = 300; pd.options.display.max_columns = 40; print(O.to_string(index=False))
# 増える事例・減る事例の中身
q = pd.read_csv(f'{D}/profile_events.csv', parse_dates=['start', 'end']); print('検出の一覧(人が期間を直す前)と一致', len(B.merge(q[['start', 'end']], on=['start', 'end'])), '/', len(q)); d = X.merge(B, on=['start', 'end'], how='left', indicator=True); print('期間が違うもの', d.event[d._merge == 'left_only'].tolist())
lost = good[~ov(good, B)]; print('今の条件に入らない確認済み', lost.event.tolist()); O = []; bz = det(5, 20, 1.0)[1]
def desc(n, E, z):
    if not len(E): return dict(組=n, 数=0)
    a = [(s, e) for s, e in zip(E.start, E.end)]; md = lambda x: np.array([x[s:e].median() for s, e in a]); h = (E.end - E.start) / pd.Timedelta('1h') + 1; ngt = np.array([(I[(I >= s) & (I <= e)].hour.isin(list(range(17, 24)) + list(range(0, 10)))).mean() for s, e in a]); lo = md(z.lon)
    return dict(組=n, 数=len(E), 傾度=np.nanmedian(md(z.G)), 時間=h.median(), 六から八時間=(h <= 8).mean(), 夜だけ17から9時=(ngt == 1).mean(), 銚子ws=np.median(md(P.cho_ws)), 館山ws=np.median(md(P.tat_ws)), 熊谷上空の南風=np.nanmedian(md(f.katm if 'katm' in f else f.kum)), 海岸東=(lo >= 140.3).mean(), CAD=ov(E, T['CAD85']).mean())
O.append(desc('今の300', now, bz))
for s in ((3, 20, 1.0), (4, 20, 1.0), (5, 25, 1.0), (5, 30, 1.0), (5, 40, 1.0), (5, 20, .5)):
    E, z = det(*s); N = E[~ov(E, X)]; O.append(desc(f'新しい {s}', N, z)); print(s, '戻る確認済み', lost.event[ov(lost, E)].tolist(), ' 違う10に当たる', T['違う10'].event[ov(T['違う10'], E)].tolist())
for s in ((6, 20, 1.0), (7, 20, 1.0), (5, 15, 1.0), (5, 10, 1.0), (5, 20, 2.0)): E, z = det(*s); O.append(desc(f'消える {s}', now[~ov(now, E)], bz)); print(s, '消える確認済み', now.event[~ov(now, E) & now.label.notna()].tolist())
print(pd.DataFrame(O).round(2).to_string(index=False))
