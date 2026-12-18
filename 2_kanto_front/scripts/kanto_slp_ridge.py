"""海面気圧で、関東の内陸に気圧の尾根(CAD)があるかを数字にする(試し)。

尾根の強さ(ridge, hPa): 12の気象官署(水戸・つくば・宇都宮・前橋・熊谷・秩父・東京・銚子・千葉・勝浦・館山・横浜)の
  海面気圧に、毎時、平面(P = a + b·東西 + c·南北)を当てはめる。平面は関東全体のなだらかな気圧の傾き(総観規模)を表す。
  平面からのずれ(残差)の「内陸4地点(前橋・熊谷・宇都宮・つくば)の平均 − 海岸3地点(銚子・勝浦・館山)の平均」を尾根の強さとする。
  正なら、全体の傾きでは説明できないほど内陸の気圧が高い(内陸が盛り上がっている = 尾根)。
  あわせて、単純な差 dP = 内陸4地点の平均 − 海岸3地点の平均 も出す(全体の傾きを含む)。
比べるもの: 11〜3月の全時刻(16冬)、南北向きの線の新しい事例(ns_cad_profiler.csv の124事例)、CAD の候補19事例、
  CAD らしい日(ユーザーが天気図で確認した 2018-03-21・2023-02-10 と、南岸低気圧の 2016-01-18・2024-02-05)。
結果(2026-12-18): 平面の残差の尾根は CAD らしい日を分けられなかった(2018-03-21 が −0.27)。関東の官署の範囲が尾根の
  広がりより狭く、平面に尾根が吸収されるためとみられる。単純な差 dP の方が分けられる(dP ≥ 2 hPa で CAD らしい4日をすべて含む)。
出力: <data>/slp_ridge_hourly.csv(11〜3月の毎時)、slp_ridge_summary.md、ns_cad_slp.csv(124事例に dP と尾根の強さを加えたもの)
使い方: python3 kanto_slp_ridge.py <data>
"""
import sys
import numpy as np, pandas as pd

D = sys.argv[1]
P = pd.read_csv(f'{D}/slp_hourly.csv.gz', parse_dates=['time'], index_col='time')
XY = {'水戸': (36.380, 140.467), 'つくば（館野）': (36.057, 140.125), '宇都宮': (36.548, 139.868), '前橋': (36.405, 139.060),
      '熊谷': (36.150, 139.380), '秩父': (35.992, 139.077), '東京': (35.692, 139.750), '銚子': (35.738, 140.857),
      '千葉': (35.602, 140.103), '勝浦': (35.150, 140.320), '館山': (34.987, 139.865), '横浜': (35.438, 139.652)}
INL = ['前橋', '熊谷', '宇都宮', 'つくば（館野）']; CST = ['銚子', '勝浦', '館山']
names = list(XY); lat = np.array([XY[n][0] for n in names]); lon = np.array([XY[n][1] for n in names])
x = (lon - 140) * 111.2 * np.cos(np.radians(36)); y = (lat - 36) * 111.2
P = P[(P.index >= '2009-11-01') & (P.index < '2025-04-02') & P.index.month.isin([11, 12, 1, 2, 3])][names]
V = P.values; ok = np.isfinite(V)
res = np.full(V.shape, np.nan)
A = np.c_[np.ones(len(names)), x, y]
for i in range(len(V)):
    m = ok[i]
    if m.sum() < 9: continue
    c, *_ = np.linalg.lstsq(A[m], V[i, m], rcond=None)
    res[i, m] = V[i, m] - A[m] @ c
R = pd.DataFrame(res, index=P.index, columns=names)
H = pd.DataFrame({'ridge': R[INL].mean(axis=1) - R[CST].mean(axis=1), 'dP': P[INL].mean(axis=1) - P[CST].mean(axis=1)})
H.round(2).to_csv(f'{D}/slp_ridge_hourly.csv')

E = pd.read_csv(f'{D}/ns_cad_profiler.csv', parse_dates=['start', 'end'])
E['ridge'] = [H.ridge.loc[a:b].mean() for a, b in zip(E.start, E.end)]
E['dP'] = [H.dP.loc[a:b].mean() for a, b in zip(E.start, E.end)]
E['cand'] = (E.choshi >= 6) & ((E.cap_mito >= 50) | (E.cap_mito.isna() & (E.cap_kumagaya >= 50)))
q = H.ridge.quantile([.5, .9, .95, .99])
M = ['# 海面気圧で見る関東の内陸の尾根(試し)', '',
     '尾根の強さ = 12官署の海面気圧に平面を当てはめた残差の「内陸4地点 − 海岸3地点」(hPa)。正 = 内陸が盛り上がる。', '',
     f'11〜3月の全時刻(16冬): 中央値 {q[.5]:+.2f}、上位10% {q[.9]:+.2f}、上位5% {q[.95]:+.2f}、上位1% {q[.99]:+.2f} hPa。', '',
     '| グループ | 事例 | 尾根の強さの中央値 | 上位10%以上の事例 | dP の中央値 |', '|---|---|---|---|---|']
for k, g in (('南北向きの線の新しい事例', E), ('銚子 6 m/s以上', E[E.choshi >= 6]), ('銚子 6 m/s未満', E[E.choshi < 6]), ('CAD の候補(上空の風も満たす)', E[E.cand])):
    M.append(f'| {k} | {len(g)} | {g.ridge.median():+.2f} | {(g.ridge >= q[.9]).sum()}({(g.ridge >= q[.9]).mean() * 100:.0f}%) | {g.dP.median():+.2f} |')
M += ['', 'CAD らしい日と CAD の候補(尾根の強さの大きい順):', '',
      E[E.cad_day | E.cand].sort_values('ridge', ascending=False)[['start', 'end', 'dur', 'choshi', 'mito', 'cap_mito', 'ridge', 'dP', 'cand', 'cad_day']]
      .assign(start=lambda x: x.start.dt.strftime('%Y-%m-%d %H'), end=lambda x: x.end.dt.strftime('%m-%d %H')).round(2).to_string(index=False)]
qd = H.dP.quantile([.5, .9, .95])
M += ['', '## 単純な差 dP(内陸4地点 − 海岸3地点)で分ける', '',
      f'11〜3月の全時刻: 中央値 {qd[.5]:+.2f}、上位10% {qd[.9]:+.2f}、上位5% {qd[.95]:+.2f} hPa。事例の dP と銚子の平均風速の相関 {np.corrcoef(E.dP, E.choshi)[0, 1]:.2f}。', '',
      '| dP のしきい値 | 残る事例(124中) | CAD らしい4日 | CAD の候補(19中) | 銚子 6 m/s以上 | 水戸の北風の層 500 m以上(判定できる事例中) |', '|---|---|---|---|---|---|']
for th in (1.5, 2.0, 2.5, 3.0):
    x = E[E.dP >= th]
    M.append(f'| {th:.1f} hPa | {len(x)} | {int(x.cad_day.sum())} | {int(x.cand.sum())} | {(x.choshi >= 6).sum()} | {(x.mito >= 500).sum()}/{x.mito.notna().sum()} |')
x = E[E.dP >= 2]
M += ['', 'dP ≥ 2 hPa(11〜3月の上位5%)の事例:', '', x.sort_values('start')[['start', 'end', 'dur', 'choshi', 'mito', 'cap_mito', 'dP', 'cand', 'cad_day']]
      .assign(start=lambda y: y.start.dt.strftime('%Y-%m-%d %H'), end=lambda y: y.end.dt.strftime('%m-%d %H')).round(2).to_string(index=False)]
E.assign(start=E.start.dt.strftime('%Y-%m-%d %H'), end=E.end.dt.strftime('%Y-%m-%d %H')).round(2).to_csv(f'{D}/ns_cad_slp.csv', index=False)
open(f'{D}/slp_ridge_summary.md', 'w').write('\n'.join(M)); print('\n'.join(M))
