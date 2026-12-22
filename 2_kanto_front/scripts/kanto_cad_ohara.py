"""Ohara and Yamazaki (2024, SOLA) の方法で CAD を見つける(16冬の11〜3月)。

【方法(論文 2.1 節)】 銚子(1)・前橋(2)・高田(3)の海面気圧 p から、山脈に直角な向きの気圧の曲がり具合
  ∇²p = [(p3 − p2)/d23 − (p2 − p1)/d12] / (½(d23 + d12))   (d は地点間の距離 km)
を毎時計算し、次の5条件がそろう時刻を CAD とする。
  (1) ∇²p < 平均 − 標準偏差      (前橋に気圧の尾根がある)
  (2) p1 < p2 かつ p3 < p2        (前橋が両側より高い)
  (3) θ2 < θ1                     (前橋の温位が銚子より低い = 冷たい空気がたまっている)
  (4) p4 − p2 ≥ 1.0 hPa(p4 = 仙台)(尾根が北から南へのびる)
  (5) |p3 − p1| < 4.0 hPa、または 両側の気圧の傾きの比がどちらも 10 未満(尾根の形がはっきりしている)
  ・条件を満たす時刻が3時間以内に2回あれば、その間も満たすとみなす
  ・6時間以上続いたら1事例。6時間続いたあとは (4)(5) をゆるめ、(1)〜(3) だけで続きを延ばす
  ・12時間以内に続く事例は1つにまとめる
【論文との違い】
  ・平均と標準偏差は、論文は40年の全季節、ここは手元にある16冬の11〜3月から計算(高田・仙台の海面気圧が冬だけのため)。
  ・温位は、前橋・銚子の現地気圧(実測、11〜3月)とアメダスの気温から計算。現地気圧が欠けた時刻だけ、
    海面気圧・気温・標高から逆算し、実測との平均のずれ(前橋 0.18、銚子 0.97 hPa)を引いた値で埋める。
出力: <data>/cad_ohara_hourly.csv(毎時の ∇²p と条件)、cad_ohara_events.csv、cad_ohara_summary.md
使い方: python3 kanto_cad_ohara.py <hourly.pkl> <data>
"""
import sys, pickle, math
import numpy as np, pandas as pd

A = pickle.load(open(sys.argv[1], 'rb')); D = sys.argv[2]
XY = {'銚子': (35.738, 140.857), '前橋': (36.405, 139.060), '高田': (37.107, 138.247), '仙台': (38.262, 140.897)}
def km(a, b):
    (la1, lo1), (la2, lo2) = XY[a], XY[b]; p1, p2 = math.radians(la1), math.radians(la2)
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo2 - lo1) / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))
d12, d23 = km('銚子', '前橋'), km('前橋', '高田')
S = pd.read_csv(f'{D}/slp_hourly.csv.gz', parse_dates=['time'], index_col='time')[['銚子', '前橋']]
S2 = pd.read_csv(f'{D}/slp_hourly_surround.csv.gz', parse_dates=['time'], index_col='time')[['高田', '仙台']]
IDX = pd.date_range('2009-11-01 01:00', '2025-04-01 00:00', freq='h'); IDX = IDX[IDX.month.isin([11, 12, 1, 2, 3])]
X = S.join(S2, how='outer').reindex(IDX)
p1, p2, p3, p4 = X['銚子'], X['前橋'], X['高田'], X['仙台']
# 温位
PST = pd.read_csv(f'{D}/station_pressure_hourly.csv.gz', parse_dates=['time'], index_col='time').reindex(IDX)
Z, BIAS = {'前橋': 112, '銚子': 20}, {'前橋': 0.179, '銚子': 0.967}
TH = {}
for n in Z:
    T = A[n].temp.reindex(IDX); z = Z[n]
    approx = X[n] * (1 - 0.0065 * z / (T + 0.0065 * z + 273.15)) ** 5.257 - BIAS[n]
    p = PST[n].fillna(approx)
    TH[n] = (T + 273.15) * (1000 / p) ** 0.2857
lap = ((p3 - p2) / d23 - (p2 - p1) / d12) / (0.5 * (d23 + d12))
mu, sd = lap.mean(), lap.std(); THR = mu - sd
g12, g23 = (p2 - p1) / d12, (p2 - p3) / d23
c1 = lap < THR
c2 = (p1 < p2) & (p3 < p2)
c3 = TH['前橋'] < TH['銚子']
c4 = (p4 - p2) >= 1.0
c5 = ((p3 - p1).abs() < 4.0) | ((g23 / g12 < 10) & (g12 / g23 < 10))
ok_all = (c1 & c2 & c3 & c4 & c5).fillna(False).values
ok_rel = (c1 & c2 & c3).fillna(False).values


def fill(ok):
    """3時間以内に2回満たせば、その間も満たすとみなす(連続した時刻の並びの上で)。"""
    o = ok.copy(); idx = np.flatnonzero(ok)
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= 3 and (IDX[b] - IDX[a]) <= pd.Timedelta('3h'): o[a:b] = True
    return o


fa, fr = fill(ok_all), fill(ok_rel)
ev = []; i = 0; n = len(IDX)
while i < n:
    if not fa[i]: i += 1; continue
    j = i
    while j + 1 < n and fa[j + 1] and IDX[j + 1] - IDX[j] == pd.Timedelta('1h'): j += 1
    if j - i + 1 >= 6:
        while j + 1 < n and fr[j + 1] and IDX[j + 1] - IDX[j] == pd.Timedelta('1h'): j += 1   # (4)(5) をゆるめて延ばす
        ev.append([IDX[i], IDX[j]])
    i = j + 1
M = []
for a, b in ev:                                         # 12時間以内に続くものはまとめる
    if M and a - M[-1][1] <= pd.Timedelta('12h'): M[-1][1] = max(M[-1][1], b)
    else: M.append([a, b])
E = pd.DataFrame(M, columns=['start', 'end']); E['dur'] = ((E.end - E.start) / pd.Timedelta('1h')).astype(int) + 1
E['winter'] = [a.year if a.month >= 11 else a.year - 1 for a in E.start]
E['month'] = E.start.dt.month
# 259事例との重なり
F = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end'])
E['front'] = [((F.start <= b) & (F.end >= a)).sum() for a, b in zip(E.start, E.end)]
C9 = pd.read_csv(f'{D}/../../archive/2_cad_trials/data/cad_events_226.csv', parse_dates=['start', 'end']); C9 = C9[C9.cad]
F['dur'] = ((F.end - F.start) / pd.Timedelta('1h')).astype(int) + 1
F['ohara'] = [((E.start <= b) & (E.end >= a)).any() for a, b in zip(F.start, F.end)]
C9['ohara'] = [((E.start <= b) & (E.end >= a)).any() for a, b in zip(C9.start, C9.end)]
H = pd.DataFrame({'lap': lap, 'c1': c1, 'c2': c2, 'c3': c3, 'c4': c4, 'c5': c5, 'th_maebashi': TH['前橋'], 'th_choshi': TH['銚子']}, index=IDX)
H.round(4).to_csv(f'{D}/cad_ohara_hourly.csv.gz', index_label='time')
E.assign(start=E.start.dt.strftime('%Y-%m-%d %H'), end=E.end.dt.strftime('%Y-%m-%d %H')).to_csv(f'{D}/cad_ohara_events.csv', index=False)
F[['event', 'start', 'end', 'dur', 'ohara']].assign(start=F.start.dt.strftime('%Y-%m-%d %H'), end=F.end.dt.strftime('%Y-%m-%d %H')).to_csv(f'{D}/speed_spans_ohara.csv', index=False)

OH = {11: 45, 12: 34, 1: 38, 2: 39, 3: 54}                 # Ohara and Yamazaki (2024) 表1、40年(1980〜2019)
MON = [11, 12, 1, 2, 3]
L = ['# Ohara and Yamazaki (2024) の方法による CAD(16冬 2009/10〜2024/25、11〜3月)', '',
     f'地点間の距離: 銚子–前橋 {d12:.1f} km、前橋–高田 {d23:.1f} km。∇²p の平均 {mu * 1e4:.3f}、標準偏差 {sd * 1e4:.3f}(×10⁻⁴ hPa/km²)、'
     f'条件(1)のしきい値 {THR * 1e4:.3f}。', '',
     '各条件を満たす時刻の割合(11〜3月): ' + '、'.join(f'({k}) {v.mean() * 100:.1f}%' for k, v in zip(range(1, 6), (c1, c2, c3, c4, c5)))
     + f'、5つすべて {ok_all.mean() * 100:.1f}%。', '',
     f'## 事例数: {len(E)}(1冬あたり {len(E) / 16:.1f})。継続時間の中央値 {E.dur.median():.0f} 時間(10〜90% {E.dur.quantile(.1):.0f}〜{E.dur.quantile(.9):.0f})', '',
     '| 月 | ' + ' | '.join(map(str, MON)) + ' | 11〜3月 |', '|---' * 7 + '|',
     '| この研究(1冬あたり) | ' + ' | '.join(f'{(E.month == m).sum() / 16:.2f}' for m in MON) + f' | {len(E) / 16:.2f} |',
     '| Ohara and Yamazaki (2024)(1年あたり、1980〜2019) | ' + ' | '.join(f'{OH[m] / 40:.2f}' for m in MON) + f' | {sum(OH.values()) / 40:.2f} |', '',
     '冬ごとの事例数: ' + '、'.join(f'{w}/{str(w + 1)[2:]} {(E.winter == w).sum()}' for w in range(2009, 2025)), '',
     '## 局地前線(259事例)との関係', '',
     f'- CAD のうち、259事例の前線と期間が重なるもの: **{(E.front > 0).sum()} / {len(E)}**({(E.front > 0).mean() * 100:.0f}%)',
     f'- 259事例のうち、CAD と期間が重なるもの: {F.ohara.sum()} / {len(F)}({F.ohara.mean() * 100:.0f}%)',
     f'- 以前の条件(地衡風と内陸の気圧の高まり)の CAD 9事例のうち、Ohara の CAD と重なるもの: {C9.ohara.sum()} / 9'
     + '(重ならない: ' + '、'.join(C9[~C9.ohara].start.dt.strftime('%Y-%m-%d %H')) + ')', '',
     '## 事例の一覧', '', E.assign(start=E.start.dt.strftime('%Y-%m-%d %H'), end=E.end.dt.strftime('%m-%d %H')).to_string(index=False)]
open(f'{D}/cad_ohara_summary.md', 'w').write('\n'.join(L)); print('\n'.join(L[:24]))
