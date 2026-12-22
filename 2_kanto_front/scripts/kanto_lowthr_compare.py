"""しきい値を下げた格子法(nm_runs_low.npz)に、夜間冷却を除く条件を足したときの比較。

条件の組み合わせ:
  温度傾度: 上位40・30・20・15・10%
  長さ 50 km 以上、風の差(南風成分か東風成分の差 ≥ 2 m/s)、6時間以上続く … 今と同じ
  夜間冷却を除く条件(どちらか一方):
    A. 暖かい側の「海からの風」(南風成分と東風成分の大きいほう、線に沿った平均)が X m/s 以上(X = 2・3・4・5)
    B. その時刻の地衡風(12官署の海面気圧から、slp_gradient_hourly.csv の gs)が Y m/s 以上(Y = 5・8・10。11〜3月の25%値 4.9、中央値 7.8)
       → 観測値ではないので使わない(ユーザー判断、2026-12-22)。比較のため残す。
    C. その時刻の関東の観測点(標高200 m以下の60地点)の平均風速が Z m/s 以上(Z = 2.0・2.5・3.0。11〜3月の中央値 2.03、75%値 2.85)
    D. その時刻の銚子の風速が W m/s 以上(W = 5・7。藤部(1990)は銚子の 5 m/s 以上で沿岸前線を調べた)
比べる量:
  1冬あたりの事例数、夜(18〜6時)に始まる事例の割合
  目視の答え合わせ(front_event_labels.csv: 前線とした日を拾うか、前線でないとした日を拾わないか。その日の0〜23時に事例がかかれば拾ったとする)
  夕方(15〜21時)に始まる事例の割合(夜間冷却は夕方に始まりやすい)
  論文の方法の CAD 85事例のうち、事例と期間が重なるもの。よい5事例(No.1023, 1028, 1039, 1079, 1084)を拾うか
出力: <data>/lowthr_compare.csv、lowthr_compare.md
使い方: python3 kanto_lowthr_compare.py <data> <hourly.pkl> <stations.csv>
"""
import sys, itertools
import numpy as np, pandas as pd
from kanto_grid_cells import event_spans

D = sys.argv[1]
R = np.load(f'{D}/nm_runs_low.npz'); THRS, PCTS = R['thrs'], R['pcts']
X = pd.DataFrame({c: R[c] for c in ['t', 'k', 'len', 'G', 'dv', 'de', 'lat', 'lon', 'wu', 'wv', 'cu', 'cv']})
X['t'] = pd.to_datetime(X.t.astype('int64')); X['k'] = X.k.astype(int)
X['onshore'] = np.maximum(X.wv, -X.wu)                       # 暖かい側の海からの風(南風成分と東風成分の大きいほう)
IDX = pd.date_range('2009-11-01 01:00', '2025-04-01 00:00', freq='h'); INW = IDX.month.isin([11, 12, 1, 2, 3])
C = pd.read_csv(f'{D}/cad_ohara_events.csv', parse_dates=['start', 'end'])
GOOD = [1023, 1028, 1039, 1079, 1084]
L = pd.read_csv(f'{D}/front_event_labels.csv'); L['d'] = pd.to_datetime(L.date, errors='coerce'); L = L[L.d.notna()]
LF, LN = L[L.label == 'front'].d, L[L.label == 'not_front'].d
XS = [(None, None)] + [('A', x) for x in (2, 3, 4, 5)] + [('B', y) for y in (5, 8, 10)] + [('C', z) for z in (2.0, 2.5, 3.0)] + [('D', w) for w in (5, 7)]
import pickle
from kanto_common import load_stations
_A = pickle.load(open(sys.argv[2], 'rb')); _S = load_stations(sys.argv[3])
MWS = pd.DataFrame({n: _A[n].ws.reindex(IDX) for n in _S if n in _A}).mean(axis=1); CHO = _A['銚子'].ws.reindex(IDX)
GS = pd.read_csv(f'{D}/slp_gradient_hourly.csv', parse_dates=['time']).set_index('time').gs

rows = []
for k, xw in itertools.product(range(len(THRS)), XS):
    r = X[(X.k == k) & (X.len >= 50) & ((X.dv >= 2) | (X.de >= 2))]
    kind, v = xw
    if kind == 'A': r = r[r.onshore >= v]
    if kind == 'B': r = r[r.t.map(GS).fillna(0) >= v]
    if kind == 'C': r = r[r.t.map(MWS).fillna(0) >= v]
    if kind == 'D': r = r[r.t.map(CHO).fillna(0) >= v]
    f = pd.Series(IDX.isin(r.t.unique()) & INW, index=IDX)
    E = pd.DataFrame(event_spans(f, 6, 1), columns=['s', 'e'])
    ov = lambda a, b: bool(((E.s <= b) & (E.e >= a)).any())
    hit = lambda d: bool(((E.s <= d + pd.Timedelta('23h')) & (E.e >= d)).any())
    night = ((E.s.dt.hour >= 15) & (E.s.dt.hour < 21)).mean() * 100 if len(E) else np.nan
    rows.append(dict(pct=f'上位{int(PCTS[k])}%', thr=round(float(THRS[k]), 1), onshore={None: 'なし', 'A': f'暖かい側の海からの風 {v} m/s以上', 'B': f'地衡風 {v} m/s以上', 'C': f'関東の平均風速 {v} m/s以上', 'D': f'銚子の風速 {v} m/s以上'}[kind],
                     events=len(E), per_winter=round(len(E) / 16, 1), night_start=round(night),
                     vis_front=f'{sum(map(hit, LF))}/{len(LF)}', vis_not=f'{sum(map(hit, LN))}/{len(LN)}',
                     cad=f'{sum(ov(c.start, c.end) for c in C.itertuples())}/85',
                     good=','.join(str(n) for n in GOOD if ov(C.iloc[n - 1001].start, C.iloc[n - 1001].end)) or '-'))
T = pd.DataFrame(rows); T.to_csv(f'{D}/lowthr_compare.csv', index=False)
hdr = '| 温度傾度 | しきい値(℃/100 km) | 夜間冷却を除く条件 | 1冬の事例数 | 15〜21時に始まる割合(%) | 目視: 前線 | 目視: 前線でない | CAD と重なる | よい5事例 |'
md = ['# しきい値を下げた格子法と、夜間冷却を除く条件の比較(16冬、11〜3月、長さ50 km・風の差2 m/s・6時間)', '', hdr, '|---' * 9 + '|']
md += [f'| {r.pct} | {r.thr} | {r.onshore} | {r.per_winter} | {r.night_start} | {r.vis_front} | {r.vis_not} | {r.cad} | {r.good} |' for r in T.itertuples()]
open(f'{D}/lowthr_compare.md', 'w').write('\n'.join(md)); print('\n'.join(md))
