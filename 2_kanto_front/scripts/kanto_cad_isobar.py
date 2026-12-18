"""等圧線の走り方と気圧傾度で CAD(寒気のせき止め)の事例を選ぶ。

考え方(ユーザーの天気図の見方をそのまま数字にした): CAD では、関東の内陸(北西側)の気圧が高く、海側(南東側)が低い。
  等圧線は山沿い・海岸に沿って北東〜南西に走り、間隔が狭い(気圧傾度が大きい)。
求め方: 毎時、12の気象官署(水戸・つくば・宇都宮・前橋・熊谷・秩父・東京・銚子・千葉・勝浦・館山・横浜)の海面気圧に
  平面(P = a + b·東西 + c·南北)を当てはめる(9地点以上ある時刻だけ)。平面の傾きの向きが等圧線の走り方、大きさが気圧傾度。
  分かりやすいよう、傾きを地衡風(北緯36°、空気の密度 1.25 kg/m³)に直す。等圧線が北東〜南西に走り北西側が高いとき、
  地衡風は北東の風になる。気圧傾度 1 hPa/100 km は地衡風 約9.4 m/s。
  事例の間の地衡風を平均(ベクトル平均)して、その事例の向きと強さにする。
CAD の条件: 地衡風が北東(22.5〜67.5°、等圧線が北東〜南西に走り北西側が高い)で、強さが 11〜3月の全時刻(16冬)の上位10% 以上。
対象: 南北向きの線の新しい事例(ns_cad_profiler.csv の124事例。今の条件の風の差 ≥ 2 m/s では事例にならない南北向きの線)。
出力: <data>/slp_gradient_hourly.csv(毎時の地衡風の向き・強さ、気圧傾度)、cad_isobar_events.csv、cad_isobar_summary.md
使い方: python3 kanto_cad_isobar.py <data>
"""
import sys
import numpy as np, pandas as pd

D = sys.argv[1]
XY = {'水戸': (36.380, 140.467), 'つくば（館野）': (36.057, 140.125), '宇都宮': (36.548, 139.868), '前橋': (36.405, 139.060),
      '熊谷': (36.150, 139.380), '秩父': (35.992, 139.077), '東京': (35.692, 139.750), '銚子': (35.738, 140.857),
      '千葉': (35.602, 140.103), '勝浦': (35.150, 140.320), '館山': (34.987, 139.865), '横浜': (35.438, 139.652)}
names = list(XY); lat = np.array([XY[n][0] for n in names]); lon = np.array([XY[n][1] for n in names])
x = (lon - 140) * 111.2 * np.cos(np.radians(36)); y = (lat - 36) * 111.2           # km
P = pd.read_csv(f'{D}/slp_hourly.csv.gz', parse_dates=['time'], index_col='time')[names]
P = P[(P.index >= '2009-11-01') & (P.index < '2025-04-02')]
V = P.values; ok = np.isfinite(V); A = np.c_[np.ones(len(names)), x, y]
C = np.full((len(V), 3), np.nan)
for i in range(len(V)):
    m = ok[i]
    if m.sum() >= 9: C[i], *_ = np.linalg.lstsq(A[m], V[i, m], rcond=None)
f = 2 * 7.292e-5 * np.sin(np.radians(36)); rho = 1.25
ug = -(C[:, 2] * 0.1) / (rho * f); vg = (C[:, 1] * 0.1) / (rho * f)                  # hPa/km → Pa/m は ×0.1
H = pd.DataFrame({'ug': ug, 'vg': vg}, index=P.index)
H['gs'] = np.hypot(H.ug, H.vg); H['gd'] = np.degrees(np.arctan2(-H.ug, -H.vg)) % 360  # gd = 地衡風の吹いてくる向き
H['grad_hpa100km'] = np.hypot(C[:, 1], C[:, 2]) * 100
H.round(2).to_csv(f'{D}/slp_gradient_hourly.csv')
win = H.index.month.isin([11, 12, 1, 2, 3]) & (H.index < '2025-04-01')
Q = H.gs[win].quantile([.5, .75, .9, .95]).round(1)
THR = float(Q[.9])
NE = lambda d: (d >= 22.5) & (d < 67.5)

E = pd.read_csv(f'{D}/ns_cad_profiler.csv', parse_dates=['start', 'end'])
E['cand_wp'] = (E.choshi >= 6) & ((E.cap_mito >= 50) | (E.cap_mito.isna() & (E.cap_kumagaya >= 50)))
gs, gd = [], []
for a, b in zip(E.start, E.end):
    x_ = H.loc[a:b]; u, v = x_.ug.mean(), x_.vg.mean()
    gs.append(np.hypot(u, v)); gd.append(np.degrees(np.arctan2(-u, -v)) % 360)
E['gs'] = np.round(gs, 1); E['gd'] = np.round(gd, 0)
SEC = ['北', '北東', '東', '南東', '南', '南西', '西', '北西']
E['gsec'] = [SEC[int(((d + 22.5) % 360) // 45)] for d in E.gd]
E['cad'] = NE(E.gd) & (E.gs >= THR)
E.assign(start=E.start.dt.strftime('%Y-%m-%d %H'), end=E.end.dt.strftime('%Y-%m-%d %H')).to_csv(f'{D}/cad_isobar_events.csv', index=False)

M = ['# 等圧線の走り方と気圧傾度で選ぶ CAD の事例', '',
     '地衡風 = 12官署の海面気圧に当てはめた平面の傾きから求めた風(等圧線に沿って吹く)。北東の地衡風 = 等圧線が北東〜南西に走り、北西側(内陸)が高い。',
     f'11〜3月の全時刻(16冬)の地衡風の強さ: 中央値 {Q[.5]}、上位25% {Q[.75]}、上位10% {Q[.9]}、上位5% {Q[.95]} m/s。'
     f'全時刻のうち北東の地衡風は {NE(H.gd[win]).mean() * 100:.0f}%。', '',
     f'**CAD の条件: 事例の間の平均の地衡風が北東で、{THR} m/s 以上(上位10%)。**', '',
     '南北向きの線の124事例の地衡風の向き(事例数):', '',
     '| 向き | ' + ' | '.join(SEC) + ' |', '|---' * 9 + '|',
     '| 事例 | ' + ' | '.join(str((E.gsec == s).sum()) for s in SEC) + ' |',
     '| うち上空の風の CAD の候補(19) | ' + ' | '.join(str(((E.gsec == s) & E.cand_wp).sum()) for s in SEC) + ' |', '',
     '強さのしきい値ごと(向きは北東):', '',
     '| しきい値 | 残る事例 | 上空の風の CAD の候補(19中) | CAD らしい4日 | 銚子 6 m/s以上 |', '|---|---|---|---|---|']
for lab, th in (('上位25%', Q[.75]), ('上位10%', Q[.9]), ('上位5%', Q[.95])):
    m = NE(E.gd) & (E.gs >= th)
    M.append(f'| {lab}({th} m/s) | {m.sum()} | {(m & E.cand_wp).sum()} | {(m & E.cad_day).sum()} | {(m & (E.choshi >= 6)).sum()} |')
c = E[E.cad]
M += ['', f'選んだ事例({len(c)}):', '',
      c[['start', 'end', 'dur', 'gs', 'gd', 'choshi', 'mito', 'cap_mito', 'cand_wp', 'cad_day']]
      .assign(start=lambda z: z.start.dt.strftime('%Y-%m-%d %H'), end=lambda z: z.end.dt.strftime('%m-%d %H')).to_string(index=False), '',
      f'上空の風の候補で今回外れた事例: ' + '、'.join(E[E.cand_wp & ~E.cad].start.dt.strftime('%Y-%m-%d %H').tolist()),
      f'今回新しく入った事例(上空の風の候補でない): ' + '、'.join(c[~c.cand_wp].start.dt.strftime('%Y-%m-%d %H').tolist())]
open(f'{D}/cad_isobar_summary.md', 'w').write('\n'.join(M)); print('\n'.join(M))
