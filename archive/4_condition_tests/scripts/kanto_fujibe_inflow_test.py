"""試し(2026-12-23): 藤部 (1992) の海からの流れ込みの風 (a)(b)(銚子が東北東〜南西か、館山が東〜西南西)+ 前線形成関数の線、6時間以上。風速の下限と、熊谷の条件・総観規模の前線の形を足した場合を比べる。引数は kanto_fujibe_events_test.py と同じ。"""
import sys, pickle
import numpy as np, pandas as pd
import kanto_profile_events as PE
from kanto_profile_runs import flags
from kanto_profile_eval import truth, hit, events
A = pickle.load(open(sys.argv[1], 'rb')); D = sys.argv[3]; f = flags(D); I = f.index; g = lambda n: A[n][~A[n].index.duplicated()].reindex(I); C, T = g('銚子'), g('館山')
R = pd.read_csv(sys.argv[4], parse_dates=['t']); R = R[np.logical_or.reduce([PE.LINE[k](R) for k in PE.LINE])]; line = I.isin(R.t); rng = lambda w, a, b: ((w - a) % 360) <= ((b - a) % 360)
inf = lambda v: ((((C.ws >= v) & rng(C.wd, 67.5, 225)) | ((T.ws >= v) & rng(T.wd, 90, 247.5)))).values
X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); l = X.label.fillna(''); now = X[X.excluded.isna()]; good = now[l[now.index].str.contains('局地前線に見える|^局地前線\\(|^局地前線だけ|^CAD|暖域内の局地前線\\(|による局地前線|影響を受けた局地前線')]; TR = truth(D)
ov = lambda E, G: np.array([bool(((G.start <= b) & (G.end >= a)).any()) for a, b in zip(E.start, E.end)], bool); sfc = (~(f.sfc >= 1) & ~(f.sfcu <= -1)).values; up = ((f.kum >= 1) | f.kum.isna()).values; has = lambda E: np.array([f.turn[a:b].notna().any() for a, b in zip(E.start, E.end)], bool)
def shape(E):
    h = has(E); k = np.ones(len(E), bool); k[h] = PE.cold_types(D, f, E[h]).ctype.values != 2; return E[k].reset_index(drop=True)
O = {'今の条件(人の判断の前)': X, '今の条件(275)': now}
for v in (5, 4, 3):
    O[f'流入{v}+線'] = events(inf(v) & line, I, 6); O[f'流入{v}+線+熊谷の地上'] = events(inf(v) & line & sfc, I, 6); O[f'流入{v}+線+熊谷の地上+総観の形を除く'] = shape(O[f'流入{v}+線+熊谷の地上']); O[f'流入{v}+線+熊谷の地上と上空+総観の形を除く'] = shape(events(inf(v) & line & sfc & up, I, 6))
tab = [dict(方法=n, 事例=len(E), 今と重なる=int(ov(now, E).sum()), 新しい=int((~ov(E, X)).sum()), 確認済み=f'{hit(E, good)}/{len(good)}', **{k: f'{hit(E, TR[k])}/{len(TR[k])}' for k in ('局地20', '違う10', '総観15', '日:前線', '日:違う', 'CAD85')}, 長さ=int(((E.end - E.start) / pd.Timedelta('1h') + 1).median())) for n, E in O.items()]
pd.set_option('display.width', 300, 'display.max_columns', 30, 'display.unicode.east_asian_width', True); print(pd.DataFrame(tab).to_string(index=False)); E = O['流入5+線']; N = E[~ov(E, X)]; m = lambda s, a, b: s[a:b].mean()
N = N.assign(熊谷南風=[round(m(f.sfc, a, b), 1) for a, b in zip(N.start, N.end)], 熊谷上空=[round(m(f.kum, a, b), 1) for a, b in zip(N.start, N.end)], 理由=[('熊谷の地上' if sfc[(I >= a) & (I <= b)].mean() < .7 else '熊谷の上空' if up[(I >= a) & (I <= b)].mean() < .7 else 'ほか') for a, b in zip(N.start, N.end)]); print(N.理由.value_counts().to_dict(), '1か月ごと', N.start.dt.month.value_counts().to_dict())
q = good[~ov(good, E)]; w = lambda s, a, b: round(s.ws[a:b].mean(), 1); print('消える確認済み'); print(pd.DataFrame([(int(r.event), r.start, r.ty, w(C, r.start, r.end), round(C.wd[r.start:r.end].median()), w(T, r.start, r.end), round(T.wd[r.start:r.end].median()), r.label) for r in q.itertuples()], columns='no 始まり 型 銚子m/s 銚子風向 館山m/s 館山風向 判定'.split()).to_string(index=False))
print('\n熊谷の条件なしで、総観規模の前線の形だけを除く'); tab = []
for v in (5, 4, 3):
    E = shape(O[f'流入{v}+線']); O[f'流入{v}+線+総観の形を除く'] = E; tab.append(dict(下限=v, 事例=len(E), 今と重なる=int(ov(now, E).sum()), 新しい=int((~ov(E, X)).sum()), 確認済み=f'{hit(E, good)}/{len(good)}', **{k: f'{hit(E, TR[k])}/{len(TR[k])}' for k in ('局地20', '違う10', '総観15', '日:前線', '日:違う', 'CAD85')}))
print(pd.DataFrame(tab).to_string(index=False))
for v in (5, 3):
    E = O[f'流入{v}+線+総観の形を除く']; Lo = now[~ov(now, E)]; print(f'流入{v}: 今の一覧から消える', len(Lo), Lo.ty.value_counts().to_dict(), '今の一覧の型', now.ty.value_counts().to_dict(), 'どちらかの風の最大(中央値)', np.median([max(C.ws[a:b].median(), T.ws[a:b].median()) for a, b in zip(Lo.start, Lo.end)]), '館山・銚子とも北寄りか弱い(3未満)時刻の割合', round(np.mean([1 - inf(3)[(I >= a) & (I <= b)].mean() for a, b in zip(Lo.start, Lo.end)]), 2))
    if v == 5: Lo.to_pickle(sys.argv[4].replace('lines_all.csv.gz', 'lost_inflow.pkl')); E[~ov(E, X)].to_pickle(sys.argv[4].replace('lines_all.csv.gz', 'new_inflow.pkl')); on = lambda c, r: c[(I >= r.start) & (I <= r.end)].mean(); print('消える事例のうち、流れ込みの風が6割以上の時刻にある(風以外の理由で消える)', sum(on(inf(5), r) >= .6 for r in Lo.itertuples()), '型', Lo[[on(inf(5), r) >= .6 for r in Lo.itertuples()]].ty.value_counts().to_dict(), '線+流入5(総観の形を除く前)には入る', int(ov(Lo, O['流入5+線']).sum()))
