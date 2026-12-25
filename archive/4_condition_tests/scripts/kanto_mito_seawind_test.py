"""試し(2026-12-25、ユーザーの質問): 東からの暖気を見る地点に、銚子のほかに水戸を足すとどうなるか。役割は重複するか。
水戸の海からの風 = 北北東〜南(22.5〜180°)、風速 5・4・3 m/s 以上。別の冬の水戸の風に置き換えたときと比べる。CAD のとき、水戸・銚子が線の暖かい側にいるかも見る。
使い方(2_kanto_front/scripts で): PYTHONPATH=. python3 <このファイル> <hourly.pkl> <data>"""
import sys, os, pickle
sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
import kanto_profile_events as PE
from kanto_profile_runs import flags
from kanto_profile_eval import truth, hit, events
A = pickle.load(open(sys.argv[1], 'rb')); D = sys.argv[2]; f = flags(D); I = f.index; g = lambda n: A[n][~A[n].index.duplicated()].reindex(I); rng = lambda w, a, b: ((w - a) % 360) <= ((b - a) % 360)
R = pd.read_csv(f'{D}/profile_runs.csv.gz', parse_dates=['t']).iloc[PE.front_lines(D)[3]]; line = np.asarray(I.isin(R.t)); T = truth(D); M, C, K = g('水戸'), g('銚子'), g('熊谷')
X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); now = X[X.excluded.isna()]; G = pd.read_csv('../data/trial/event_exclusions_275.csv', parse_dates=['start', 'end']); l = G.label.fillna(''); good = G[G.excluded.isna() & l.str.contains('局地前線に見える|^局地前線\\(|^局地前線だけ|^CAD|暖域内の局地前線\\(|による局地前線|影響を受けた局地前線')]
cho, tat = f.sea_cho.values, f.sea_tat.values; W = cho | tat; ov = lambda E, q: np.array([bool(((q.start <= b) & (q.end >= a)).any()) for a, b in zip(E.start, E.end)], bool)
def det(w):
    E = events(w & line, I, 6); return E[(PE.cold_types(D, f, E).ctype != 2).values].reset_index(drop=True)
row = lambda E: dict(事例=len(E), 確認済み=hit(E, good), 違う10=hit(E, T['違う10']), 日違う=hit(E, T['日:違う']), CAD=hit(E, T['CAD85'])); mito = lambda v: ((M.ws >= v) & rng(M.wd, 22.5, 180)).values
win = np.where(I.month >= 11, I.year, I.year - 1); key = [(t.month, t.day, t.hour) for t in I]; O = {'今(銚子・館山)': row(det(W)), '館山だけ': row(det(tat))}
for v in (5, 4, 3):
    m = mito(v); q = line & m; print(f'水戸 {v} m/s: 線のある時刻 {q.sum()}、うち銚子も満たす {cho[q].mean():.0%}、銚子か館山 {W[q].mean():.0%}'); E = det(W | m); O[f'+ 水戸 {v}'] = row(E); N = E[~ov(E, X)]; print('   新しい事例', [(str(a)[:13], str(b)[:13]) for a, b in zip(N.start, N.end)]); O[f'銚子を水戸 {v} に替える'] = row(det(tat | m))
    if v == 3:
        tab = {(w, k): x for w, k, x in zip(win, key, m)}; P = pd.DataFrame([row(det(W | np.array([tab.get((2009 + (w - 2009 + s) % 16, k), False) for w, k in zip(win, key)]))) for s in (2, 5, 8, 11)]); O['+ 別の冬の水戸 3(平均)'] = P.mean().round(1).to_dict()
print(pd.DataFrame(O).T.to_string())
c = T['CAD85']; inn = np.zeros(len(I), bool)
for a, b in zip(c.start, c.end): inn |= (I >= a) & (I <= b)
lt = pd.Series(np.nan, I); z = R.drop_duplicates('t').set_index('t')
for nm, q in (('CAD85 の期間で線のある時刻', inn & line), ('そのうち今の条件の風がある時刻', inn & line & W), ('300事例で銚子を満たし線が東寄り(>=140.3E)', cho & line & (z.lon.reindex(I).values >= 140.3))):
    s = pd.DataFrame({n: dict(風速の中央値=g(n).ws[q].median(), 五m以上=(g(n).ws[q] >= 5).mean(), 三m以上=(g(n).ws[q] >= 3).mean(), 海からの向き=rng(g(n).wd[q], 22.5, 180).mean(), 熊谷との気温差=(g(n).temp - K.temp)[q].median(), 銚子との気温差=(g(n).temp - C.temp)[q].median()) for n in ('銚子', '水戸', '館山')}).round(2); print(nm, q.sum()); print(s.to_string()); d = (M.temp - K.temp)[q] / (C.temp - K.temp)[q].where((C.temp - K.temp)[q] > 2); print('  水戸が銚子寄り(暖かい側)の割合', round((d.dropna() > .5).mean(), 2))
print(G[G.event.isin([249])][['event', 'start', 'end', 'label']].to_string())
n = []
for a, b in zip(c.start, c.end):
    q = (I >= a) & (I <= b) & line; r = ((M.temp - K.temp) / (C.temp - K.temp))[q & ((C.temp - K.temp) > 2).values]; n.append((q.sum(), (r > .5).sum(), len(r)))
n = np.array(n); print('CAD85のうち線が6時間以上', (n[:, 0] >= 6).sum(), ' 水戸が半分以上の時刻で暖かい側', ((n[:, 1] >= n[:, 2] / 2) & (n[:, 0] >= 6) & (n[:, 2] > 0)).sum(), ' 一度でも', ((n[:, 1] > 0) & (n[:, 0] >= 6)).sum())
