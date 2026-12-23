"""試し(2026-12-23、ユーザーの案): 「局地前線の事例か」を藤部の方法で決め、「どこにあるか」を前線形成関数の線で決める。
  通過 = 藤部 (1992) の (a)〜(g) を満たす暖かい(冷たい)空気の通過が8地点以上のかたまり(fujibe_candidates.csv。目視の (h) と、線として追えるかの確認はなし)
  流入 = 藤部 (1992) の (a)(b): 銚子が東北東〜南西か、館山が東〜西南西で、5 m/s 以上。毎時、線があり、6時間以上
  沿岸 = 藤部 (1990): 北東・南東(銚子が北北東〜東北東・東〜南南東、5 m/s 以上。測線 銚子・香取・我孫子・さいたま・寄居)か、南西(館山が南〜西南西、5 m/s 以上。測線 館山・木更津・船橋・つくば・真岡・(塩谷))で、
         測線の隣どうしの気温差(海側 − 内陸側、標高は 5 ℃/km で直す)の最大が 3 ℃ 以上。毎時、6時間以上。線の条件をつける場合とつけない場合
使い方(2_kanto_front/scripts で): PYTHONPATH=. python3 <このファイル> <hourly.pkl> <stations.csv> <data> <全時刻の線 lines_all.csv.gz>"""
import sys, pickle
import numpy as np, pandas as pd
import kanto_profile_events as PE
from kanto_common import load_stations
from kanto_profile_runs import flags
from kanto_profile_eval import truth, hit, events
A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); D = sys.argv[3]; f = flags(D); I = f.index; g = lambda n: A[n][~A[n].index.duplicated()].reindex(I)
R = pd.read_csv(sys.argv[4], parse_dates=['t']); R = R[np.logical_or.reduce([PE.LINE[k](R) for k in PE.LINE])]; line = I.isin(R.t); LT = {k: I.isin(R.t[PE.LINE[k](R)]) for k in PE.LINE}
rng = lambda w, a, b: ((w - a) % 360) <= ((b - a) % 360); C, T = g('銚子'), g('館山'); alt = lambda n: S[n][2] if n in S else 0
gap = lambda L: pd.concat([(g(a).temp + alt(a) * .005) - (g(b).temp + alt(b) * .005) for a, b in zip(L, L[1:])], axis=1).max(axis=1)
E1 = gap(['銚子', '香取', '我孫子', 'さいたま', '寄居']); W1 = gap([n for n in ('館山', '木更津', '船橋', 'つくば（館野）', '真岡', '塩谷') if n in A and n in S])
reg = lambda v: ((C.ws >= v) & (rng(C.wd, 11.25, 78.75) | rng(C.wd, 78.75, 168.75)), (T.ws >= v) & rng(T.wd, 168.75, 258.75))
X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); l = X.label.fillna(''); now = X[X.excluded.isna()]; good = now[l[now.index].str.contains('局地前線に見える|^局地前線\\(|^局地前線だけ|^CAD|暖域内の局地前線\\(|による局地前線|影響を受けた局地前線')]; bad = X[X.excluded.notna()]; TR = truth(D)
ov = lambda E, G: np.array([bool(((G.start <= b) & (G.end >= a)).any()) for a, b in zip(E.start, E.end)], bool); q = PE.shape_ok(f).values
Fc = pd.read_csv('../data/fujibe_candidates.csv', parse_dates=['start', 'end']); O = {'今の条件(275事例)': now}
for n, s in (('通過8地点以上(暖)', [1]), ('通過8地点以上(暖・冷)', [1, -1])):
    c = Fc[Fc.sign.isin(s)].sort_values('start'); O[n] = c; k = np.array([line[(I >= a) & (I <= b)].mean() for a, b in zip(c.start, c.end)]); O[n + ' + 線'] = c[k > 0]; print(n, '線が1時間でもある', (k > 0).mean().round(2), '半分以上の時刻にある', (k >= .5).mean().round(2))
inf = ((C.ws >= 5) & rng(C.wd, 67.5, 225)) | ((T.ws >= 5) & rng(T.wd, 90, 247.5)); O['流入 + 線'] = events(inf.values & line, I, 6)
for v in (5, 3):
    a, b = reg(v); e, w = (a & (E1 >= 3)).values, (b & (W1 >= 3)).values; O[f'沿岸 {v} m/s(線なし)'] = PE.union({'東': events(e, I, 6), '南': events(w, I, 6)}); O[f'沿岸 {v} m/s + 線'] = PE.union({'東': events(e & line, I, 6), '南': events(w & line, I, 6)})
    O[f'沿岸 {v} m/s + 型の合う線'] = PE.union({'東': events(e & LT['東'], I, 6), '南': events(w & LT['南'], I, 6)}); O[f'沿岸の風だけ {v} m/s + 型の合う線'] = PE.union({'東': events(a.values & LT['東'], I, 6), '南': events(b.values & LT['南'], I, 6)})
    O[f'沿岸 {v} m/s + 線 + 熊谷'] = PE.union({'東': events(e & line & q, I, 6), '南': events(w & line & q, I, 6)})
tab = []
for n, E in O.items():
    h = E.start.dt.hour; tab.append(dict(方法=n, 事例=len(E), 冬あたり=round(len(E) / 16, 1), 今と重なる=int(ov(now, E).sum()), 新しい=int((~ov(E, now)).sum()), 確認済み=f'{hit(E, good)}/{len(good)}', 外した17=hit(E, bad), **{k: f'{hit(E, TR[k])}/{len(TR[k])}' for k in ('局地20', '違う10', '総観15', '日:前線', '日:違う', 'CAD85')}, よいCAD=hit(E, TR['CADよい5']), 長さ=int(((E.end - E.start) / pd.Timedelta('1h') + 1).median())))
pd.set_option('display.width', 300, 'display.max_columns', 30, 'display.unicode.east_asian_width', True); tab = pd.DataFrame(tab); print(tab.to_string(index=False)); pd.to_pickle((O, good), sys.argv[4].replace('lines_all.csv.gz', 'fj.pkl'))
h = pd.DataFrame(dict(線=line, 流入=inf, 沿岸東=reg(5)[0] & (E1 >= 3), 沿岸南=reg(5)[1] & (W1 >= 3))); print(h.mean().round(3).to_dict()); print('沿岸(線の条件なし)の時刻に線がある割合', h.線[h.沿岸東].mean().round(2), h.線[h.沿岸南].mean().round(2)); on = np.zeros(len(I), bool)
for a, b in zip(now.start, now.end): on |= (I >= a) & (I <= b)
print('今の275事例の時刻のうち、沿岸の条件を満たす', (h.沿岸東 | h.沿岸南)[on].mean().round(2), '風だけ満たす', (reg(5)[0] | reg(5)[1])[on].mean().round(2), '3 m/s', (reg(3)[0] | reg(3)[1])[on].mean().round(2), '気温差だけ満たす', ((E1 >= 3) | (W1 >= 3))[on].mean().round(2))
