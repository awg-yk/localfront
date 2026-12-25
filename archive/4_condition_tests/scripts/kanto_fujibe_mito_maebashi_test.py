"""試し(2026-12-25、ユーザーの質問): Fujibe (1992) の流れ込みの条件は (a) 銚子 (b) 館山 のほかに (c) 前橋(西南西〜北北東、3 m/s 以上)(d) 水戸(北北西〜東南東、3 m/s 以上)がある。これを足すとどうなるか。
採用中の条件(銚子か館山 + 線 + 6時間 − 総観規模の前線の形)に、または / かつ で足して比べる。
使い方(2_kanto_front/scripts で): PYTHONPATH=. python3 <このファイル> <hourly.pkl> <data>"""
import sys, os, pickle
sys.path.insert(0, os.getcwd())   # 採用中の検出を読む(このフォルダの保管版ではなく)
import numpy as np, pandas as pd
import kanto_profile_events as PE
from kanto_profile_runs import flags
from kanto_profile_eval import truth, hit, events
A = pickle.load(open(sys.argv[1], 'rb')); D = sys.argv[2]; f = flags(D); I = f.index; g = lambda n: A[n][~A[n].index.duplicated()].reindex(I); rng = lambda w, a, b: ((w - a) % 360) <= ((b - a) % 360)
R = pd.read_csv(f'{D}/profile_runs.csv.gz', parse_dates=['t']).iloc[PE.front_lines(D)[3]]; line = np.asarray(I.isin(R.t)); W = (f.sea_cho | f.sea_tat).values
c = ((g('前橋').ws >= 3) & rng(g('前橋').wd, 247.5, 22.5)).values; d = ((g('水戸').ws >= 3) & rng(g('水戸').wd, 337.5, 112.5)).values
X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); now = X[X.excluded.isna()]; bad = X[X.excluded.notna()]; T = truth(D); G = pd.read_csv('../data/trial/event_exclusions_275.csv', parse_dates=['start', 'end']); l = G.label.fillna(''); good = G[G.excluded.isna() & l.str.contains('局地前線に見える|^局地前線\\(|^局地前線だけ|^CAD|暖域内の局地前線\\(|による局地前線|影響を受けた局地前線')]
ov = lambda E, q: np.array([bool(((q.start <= b) & (q.end >= a)).any()) for a, b in zip(E.start, E.end)], bool)
on = W & line; print('線があり銚子か館山の風がある時刻', on.sum(), {n: f'{v[on].mean():.0%}' for n, v in (('前橋を満たす', c), ('水戸を満たす', d), ('どちらか', c | d))}); print('水戸を満たす時刻のうち、銚子も満たす', f'{f.sea_cho.values[on & d].mean():.0%}')
q = [np.mean((c | d)[(I >= a) & (I <= b)]) for a, b in zip(now.start, now.end)]; print('300事例のうち、前橋か水戸を期間の半分以上で満たす', sum(x >= .5 for x in q), ' 1時間もない', sum(x == 0 for x in q)); O = []; W92 = ((g('銚子').ws >= 5) & rng(g('銚子').wd, 67.5, 225)).values | f.sea_tat.values
for n, w in (('1992年の4地点だけ(1990年の北東の風なし)', W92 | c | d), ('採用中: 銚子か館山', W), ('または 前橋・水戸(論文の4地点どれか)', W | c | d), ('または 水戸だけ', W | d), ('または 前橋だけ', W | c), ('かつ 前橋か水戸', W & (c | d)), ('かつ 前橋', W & c), ('かつ 水戸', W & d)):
    E = events(w & line, I, 6); E = E[(PE.cold_types(D, f, E).ctype != 2).values].reset_index(drop=True); O.append({'条件': n, '事例': len(E), '300と重なる': int(ov(now, E).sum()), '新しい': int((~ov(E, X)).sum()), '確認済み前線': f'{hit(E, good)}/{len(good)}', '12月の割合': f'{(E.start.dt.month == 12).mean():.0%}', **{k: f'{hit(E, T[k])}/{len(T[k])}' for k in ('局地20', '違う10', '総観15', '日:前線', '日:違う', 'CAD85')}})
pd.options.display.width = 250; print(pd.DataFrame(O).to_string(index=False))
# 4地点どれかにしたときに加わる事例の中身
E = events((W | c | d) & line, I, 6); E = E[(PE.cold_types(D, f, E).ctype != 2).values].reset_index(drop=True); N = E[~ov(E, X)]; C, Tt, K = g('銚子'), g('館山'), g('前橋'); m = lambda s, v: np.array([np.nanmean(v[(I >= a) & (I <= b)]) for a, b in zip(s.start, s.end)])
lost = good[~ov(good, now)]; print('300に入らない確認済み', lost.event.tolist(), ' 4地点で戻る', lost.event[ov(lost, E)].tolist())
N = N.assign(時間=[int((b - a) / pd.Timedelta('1h')) + 1 for a, b in zip(N.start, N.end)], 海の風=m(N, W.astype(float)).round(2), 前橋=m(N, c.astype(float)).round(2), 水戸=m(N, d.astype(float)).round(2), 銚子ws=m(N, C.ws.values).round(1), 館山ws=m(N, Tt.ws.values).round(1), 前橋ws=m(N, K.ws.values).round(1), 熊谷上空南風=m(N, f.kum.values).round(1))
sec = lambda s, q: ['・'.join(pd.Series(((q.wd[a:b] + 22.5) // 45 % 8)).dropna().map(dict(enumerate('北 北東 東 南東 南 南西 西 北西'.split()))).mode().iloc[:1]) for a, b in zip(s.start, s.end)]
N['銚子向き'], N['館山向き'] = sec(N, C), sec(N, Tt); L = R.groupby('t')[['lat', 'lon', 'G']].mean(); N['lat'], N['lon'], N['G'] = (([L[k][a:b].median() for a, b in zip(N.start, N.end)]) for k in ('lat', 'lon', 'G'))
print(len(N), '275にあった', int(ov(N, G[G.excluded.isna()]).sum())); print(N.銚子向き.value_counts().to_dict(), N.館山向き.value_counts().to_dict()); print('海からの風が1時間もない', int((N.海の風 == 0).sum()), '始まり18〜24時', f'{(N.start.dt.hour >= 18).mean():.0%}'); print(N.round(2).to_string(index=False))
# 1992年の4地点だけにしたときに、300事例から消えるもの
E = events((W92 | c | d) & line, I, 6); E = E[(PE.cold_types(D, f, E).ctype != 2).values].reset_index(drop=True); z = now[~ov(now, E)]; lon = R.groupby('t')[['lat', 'lon']].mean(); h = np.array([((lon[a:b].lon >= 140.3) & (lon[a:b].lat >= 35.6)).mean() >= .5 for a, b in zip(z.start, z.end)])
print('4地点(1992)で消える', len(z), ' 鹿島灘の線', int(h.sum()), ' CADと重なる', int(z.cad.sum()), ' 確認済み', z.event[z.label.notna()].tolist(), ' 戻る確認済み', lost.event[ov(lost, E)].tolist(), ' 人の判断で外した事例と重なる', int(ov(E, bad).sum()), ' 加わる', int((~ov(E, now)).sum()))
