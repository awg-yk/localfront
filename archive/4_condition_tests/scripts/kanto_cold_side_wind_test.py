"""試し(2026-12-25、ユーザーの考え「寒気側の風は重要ではない」): 寒気側の風(前橋・熊谷・水戸)が、局地前線の検出と動きに効くかを調べる。
1. 偽の前橋の試し: 前橋の風の条件を、年をずらした(同じ月日・時刻の別の冬の)前橋の風に置き換えても、足したときの効果が同じくらい出るか。
2. 300事例の、線のある時刻の風の強さ。 3. 前線の速さ(正 = 冷たい側へ進む)と、地点の風の成分の相関。
使い方(2_kanto_front/scripts で): PYTHONPATH=. python3 <このファイル> <hourly.pkl> <data>"""
import sys, os, pickle
sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
import kanto_profile_events as PE
from kanto_profile_runs import flags
from kanto_profile_eval import truth, hit, events
A = pickle.load(open(sys.argv[1], 'rb')); D = sys.argv[2]; f = flags(D); I = f.index; g = lambda n: A[n][~A[n].index.duplicated()].reindex(I); rng = lambda w, a, b: ((w - a) % 360) <= ((b - a) % 360)
R = pd.read_csv(f'{D}/profile_runs.csv.gz', parse_dates=['t']).iloc[PE.front_lines(D)[3]]; line = np.asarray(I.isin(R.t)); C = g('銚子'); T = truth(D)
X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); now = X[X.excluded.isna()]; G = pd.read_csv('../data/trial/event_exclusions_275.csv', parse_dates=['start', 'end']); l = G.label.fillna(''); good = G[G.excluded.isna() & l.str.contains('局地前線に見える|^局地前線\\(|^局地前線だけ|^CAD|暖域内の局地前線\\(|による局地前線|影響を受けた局地前線')]
W1, W2 = ((C.ws >= 5) & rng(C.wd, 67.5, 225)).values | f.sea_tat.values, (f.sea_cho | f.sea_tat).values; M = g('前橋'); c = pd.Series(((M.ws >= 3) & rng(M.wd, 247.5, 22.5)).values, index=I)
def res(w):
    E = events(w & line, I, 6); E = E[(PE.cold_types(D, f, E).ctype != 2).values].reset_index(drop=True); return dict(事例=len(E), 確認済み=hit(E, good), 違う10=hit(E, T['違う10']), 日前線=hit(E, T['日:前線']), 日違う=hit(E, T['日:違う']), CAD=hit(E, T['CAD85']))
win = np.where(I.month >= 11, I.year, I.year - 1); key = [(t.month, t.day, t.hour) for t in I]; tab = {(w, k): v for w, k, v in zip(win, key, c.values)}
for n, W in (('銚子(1992)・館山', W1), ('銚子(1990も)・館山', W2)):
    print(n, res(W)); print('  + 本物の前橋', res(W | c.values)); P = pd.DataFrame([res(W | np.array([tab.get((2009 + (w - 2009 + s) % 16, k), False) for w, k in zip(win, key)])) for s in range(1, 16, 2)]); print('  + 別の冬の前橋(8通り) 平均', P.mean().round(1).to_dict(), ' 範囲', {k: (int(P[k].min()), int(P[k].max())) for k in P})
inn = np.zeros(len(I), bool)
for a, b in zip(now.start, now.end): inn |= (I >= a) & (I <= b)
q = inn & line; print('300事例の線のある時刻', q.sum()); print(pd.DataFrame({n: dict(中央値=g(n).ws[q].median(), 二m未満=(g(n).ws[q] < 2).mean(), 三m以上=(g(n).ws[q] >= 3).mean()) for n in ('熊谷', '前橋', '水戸', '銚子', '館山')}).round(2).to_string())
S = pd.read_csv(f'{D}/speed_hourly.csv', parse_dates=['t']); S = S[S.speed.notna()]; o = []
for n in ('熊谷', '前橋', '水戸', '銚子', '館山'):
    s = g(n); v = (-s.ws * np.cos(np.radians(s.wd))).where(s.ws != 0, 0).reindex(S.t).values; u = (-s.ws * np.sin(np.radians(s.wd))).where(s.ws != 0, 0).reindex(S.t).values; d = pd.DataFrame(dict(s=S.speed.values, v=v, e=-u)); o.append((n, round(d.s.corr(d.v, method='spearman'), 2), round(d.s.corr(d.e, method='spearman'), 2)))
print('前線の速さとの順位相関(南風成分, 東風成分)', o, ' 時間数', len(S))
