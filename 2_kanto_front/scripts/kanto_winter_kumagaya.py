"""冬型のときに、熊谷の地表に薄い寒気の層があるか(2026-12-31、ユーザーの質問)。検出の条件には使わない。
冬型らしい時刻(目安) = 熊谷の上空1〜2.5 km の平均の風が西〜北北西(258.75〜348.75°)で10 m/s以上。気圧配置そのものは見ていない。11〜3月、2009/11〜2025/03。
地表の寒気の目安 = 熊谷の地上の風が上空と違う(弱い 2 m/s未満、または北東〜南の向き)、熊谷の気温が、混ざっているときより低い(奥日光 1292 m との温位の差)。
使い方: python3 kanto_winter_kumagaya.py <hourly.pkl> <data>
出力: <data>/winter_events.csv と画面
"""
import sys, pickle, glob
from multiprocessing import Pool
import numpy as np, pandas as pd


def load(f):   # 品質 128 だけ、11〜3月、熊谷、2600 m 以下。10分値を、その時刻で終わる1時間の平均に
    d = pd.read_csv(f, usecols=['time', 'station', 'height_m', 'u', 'v', 'qc']); d = d[(d.station == 'kumagaya') & (d.qc == 128) & (d.height_m <= 2600)]
    t = pd.to_datetime(d.time).dt.ceil('h'); d['hour'] = t; d = d[t.dt.month.isin([11, 12, 1, 2, 3])]; return d.groupby(['hour', 'height_m'])[['u', 'v']].mean()


P = pickle.load(open(sys.argv[1], 'rb')); D = sys.argv[2]; F = [f for f in sorted(glob.glob(f'{D}/windprofiler/wp_*.csv.gz')) if 2009 <= int(f[-11:-7]) <= 2025]
with Pool(3) as p: W = pd.concat(p.map(load, F, chunksize=1)).groupby(level=[0, 1]).mean()
z = W.index.get_level_values('height_m'); print('年', [f[-11:-7] for f in F], '高さ', sorted(set(z)))
g = lambda q: q.groupby(level='hour').mean()
A, L = g(W[z >= 1000]), g(W[z <= 700]); hr = A.index[A.index.month.isin([11, 12, 1, 2, 3]) & (A.index >= '2009-11-01') & (A.index < '2025-04-01')]
dr = lambda u, v: np.degrees(np.arctan2(-u, -v)) % 360
k = lambda n: P[n][~P[n].index.duplicated()].reindex(hr); K, N = k('熊谷'), k('奥日光（日光）'); A, L = A.reindex(hr), L.reindex(hr)
O = pd.DataFrame(dict(asp=np.hypot(A.u, A.v), adr=dr(A.u, A.v), lsp=np.hypot(L.u, L.v), ldr=dr(L.u, L.v), ws=K.ws, wd=K.wd, dth=(N.temp + .0098 * 1292) - (K.temp + .0098 * 30)))
O['冬型'] = (O.asp >= 10) & O.adr.between(258.75, 348.75); O['夜'] = (O.index.hour >= 18) | (O.index.hour <= 6)
O['地上弱い'] = O.ws < 2; O['地上西〜北'] = (O.ws >= 2) & ((O.wd >= 247.5) | (O.wd <= 11.25)); O['地上ほか'] = ~(O['地上弱い'] | O['地上西〜北']); O['下層も西〜北'] = (O.lsp >= 3) & ((O.ldr >= 247.5) | (O.ldr <= 11.25)); O = O.dropna(subset=['asp', 'ws', 'dth'])
c = ['地上西〜北', '地上弱い', '地上ほか', '下層も西〜北', 'ws', 'lsp', 'dth']; X = O[O['冬型']]
print('冬型らしい時刻', len(X), '/', len(O)); print(X.groupby('夜')[c].mean().round(2).assign(n=X.groupby('夜').size())); print('夜、地上の風で分ける'); q = X[X['夜']]; print(q.groupby('地上弱い')[c[3:]].mean().round(2)); print('夜 上空の風の強さ別'); print(q.groupby(pd.cut(q.asp, [10, 15, 20, 60]), observed=True)[c].mean().round(2).assign(n=q.groupby(pd.cut(q.asp, [10, 15, 20, 60]), observed=True).size()))
E0 = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); E0 = E0[E0.excluded.isna() & (E0.event <= 294)]; N0 = pd.read_csv(f'{D}/event_number_map_294.csv').set_index('new').no277; r = []
for i, a, b, l in zip(E0.event, E0.start, E0.end, E0.label):
    w = O[a:b]; q = w[w['冬型']]; r.append((i, a, len(w), w['冬型'].mean(), q['地上弱い'].mean(), q['地上西〜北'].mean(), q['下層も西〜北'].mean(), w.ws.mean(), isinstance(l, str), not N0.get(i, 0) <= 277))
R = pd.DataFrame(r, columns=['event', 'start', 'hours', 'winter', 'sfc_weak', 'sfc_NW', 'low_NW', 'ws', 'confirmed', 'new18']); R.round(2).to_csv(f'{D}/winter_events.csv', index=False)
H = R[R.hours > 0]; m = H[H.winter >= .5]; print('上空の観測がある事例', len(H), '半分以上が冬型らしい', len(m), '確認済み', m.confirmed.sum(), '/', H.confirmed.sum(), '加わった18のうち', m.new18.sum(), '/', H.new18.sum())
print('その事例の冬型らしい時刻: 地上弱い', m.sfc_weak.mean().round(2), '地上西〜北', m.sfc_NW.mean().round(2), '291〜700 m が西〜北', m.low_NW.mean().round(2)); print(m.event.tolist()); print('うち地上も半分以上が西〜北', m[m.sfc_NW >= .5].event.tolist()); print('確認済み', m[m.confirmed].event.tolist())
print('すべての事例の時刻のうち冬型らしい', (H.winter * H.hours).sum() / H.hours.sum())
