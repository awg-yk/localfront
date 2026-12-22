"""南北向きの線の新しい事例(ns_front_events.csv)を、上空の風(ウィンドプロファイラ)で CAD と夜の線に分けられるか調べる。

考え方: CAD なら、冷たい側(水戸・熊谷)で北寄りの冷たい空気の層が数百m〜1 kmある。夜に陸が冷えてできる線なら、
  冷たい層は薄く、プロファイラの一番低い高さ(約300 m)では北風にならないはず。
毎時の上空の風: HH-0:20〜HH:00 の10分値の平均(品質の記号128だけ。windprofiler_criterion.py と同じ)。南風成分 v。
北風の層の厚さ(地点・毎時): 有効な一番低い高さ(600 m以下に限る)から上へ、v <= -1 m/s が続く一番上の高さ。
  一番低い高さで v > -1 なら 0 m。一番低い高さが600 mより上、または有効な高さが2つ未満なら判定できない。
上に南風が乗っているか(地点・毎時): 北風の層より上、3000 m以下のどこかで v >= +1 m/s。
  CAD なら、冷たい空気の上を南寄りの暖かい空気が流れる。上まで北風なら、冬の季節風や寒気の流入で、CAD とは違う。
事例の値: 事例の時刻の北風の層の厚さの中央値と、「500 m以上の北風の層の上に南風が乗る」時刻の割合(水戸・熊谷それぞれ)。
グループ: 事例の間の銚子の平均風速(アメダス時別値)が 6 m/s 以上(風の強い48事例)と、それ未満。
CAD らしい日(ユーザーが天気図で確認): 2018-03-21、2023-02-10。南岸低気圧の日の一覧の 2016-01-18、2024-02-05 もあわせて示す。
出力: <data>/ns_cad_profiler.csv、ns_cad_profiler.md
使い方: python3 kanto_ns_cad_profiler.py <hourly.pkl> <data>
"""
import sys, glob, pickle
import numpy as np, pandas as pd

PK, D = sys.argv[1:3]
H = pickle.load(open(PK, 'rb'))
E = pd.read_csv(f'{D}/ns_front_events.csv', parse_dates=['start', 'end'])
E['choshi'] = [H['銚子'].ws.loc[a:b].mean() for a, b in zip(E.start, E.end)]
hours = pd.DatetimeIndex(sorted({t for a, b in zip(E.start, E.end) for t in pd.date_range(a, b, freq='h')}))

P = []
for f in sorted(glob.glob(f'{D}/windprofiler/wp_20*.csv.gz')):
    y = int(f[-11:-7])
    if y < 2009: continue
    w = pd.read_csv(f, parse_dates=['time'], usecols=['time', 'station', 'height_m', 'v', 'qc'])
    w = w[(w.qc == 128) & w.v.notna() & (w.height_m <= 3000) & (w.station != 'katsuura')]
    w['hour'] = w.time.dt.ceil('h'); w = w[((w.hour - w.time) <= pd.Timedelta('20min')) & w.hour.isin(hours)]
    P.append(w.groupby(['hour', 'station', 'height_m']).v.mean())
P = pd.concat(P); P = P[~P.index.duplicated()]


def depth(x):
    """x: 1時刻・1地点の (高さ, v)。(北風の層の厚さ [m], 上に南風が乗るか)。判定できなければ (NaN, NaN)。"""
    z = x.index.get_level_values('height_m').values; v = x.values
    if len(v) < 2 or z[0] > 600: return (np.nan, np.nan)
    if v[0] > -1: return (0.0, np.nan)
    k = 0
    while k + 1 < len(v) and v[k + 1] <= -1: k += 1
    return (float(z[k]), float((v[k + 1:] >= 1).any()))


R = P.groupby(level=['hour', 'station']).apply(depth)
DP = R.str[0].unstack('station')
CAP = ((R.str[0] >= 500) & (R.str[1] == 1)).astype(float).where(R.str[0].notna()).unstack('station')   # 500 m以上の北風の層の上に南風
rows = []
for e in E.itertuples():
    x = DP.loc[e.start:e.end]
    rows.append(dict(mito=x.get('mito', pd.Series(dtype=float)).median(), kumagaya=x.get('kumagaya', pd.Series(dtype=float)).median(),
                     cap_mito=CAP.loc[e.start:e.end].get('mito', pd.Series(dtype=float)).mean() * 100,
                     cap_kumagaya=CAP.loc[e.start:e.end].get('kumagaya', pd.Series(dtype=float)).mean() * 100,
                     n_mito=int(x.get('mito', pd.Series(dtype=float)).notna().sum()),
                     n_kumagaya=int(x.get('kumagaya', pd.Series(dtype=float)).notna().sum())))
E = pd.concat([E, pd.DataFrame(rows)], axis=1)
E['strong'] = E.choshi >= 6
CAD = ['2016-01-18', '2018-03-21', '2023-02-10', '2024-02-05']
E['cad_day'] = E.start.dt.strftime('%Y-%m-%d').isin(CAD) | E.end.dt.strftime('%Y-%m-%d').isin(CAD)
E.assign(start=E.start.dt.strftime('%Y-%m-%d %H'), end=E.end.dt.strftime('%Y-%m-%d %H')).round(1).to_csv(f'{D}/ns_cad_profiler.csv', index=False)

M = ['# 南北向きの線の新しい事例を、上空の風で分ける', '',
     '北風の層の厚さ = プロファイラの一番低い高さ(600 m以下)から上へ、南風成分が −1 m/s 以下(北寄り)の続く高さ。事例の時刻の中央値。0 m = 一番低い高さで北風になっていない。', '',
     '| グループ | 事例 | 水戸を判定できる事例 | 水戸の厚さの中央値 | 水戸で 500 m以上 | 水戸で「500 m以上の北風の上に南風」が半分以上の時刻 | 熊谷の厚さの中央値 | 熊谷で 500 m以上 | 熊谷で「上に南風」半分以上 |', '|---|---|---|---|---|---|---|---|---|']
for k, g in (('銚子 6 m/s以上', E[E.strong]), ('銚子 6 m/s未満', E[~E.strong]), ('すべて', E)):
    m, kk = g.mito.dropna(), g.kumagaya.dropna()
    M.append(f'| {k} | {len(g)} | {len(m)} | {m.median():.0f} m | {(m >= 500).sum()}({(m >= 500).mean() * 100:.0f}%) | '
             f'{(g.cap_mito.dropna() >= 50).sum()}({(g.cap_mito.dropna() >= 50).mean() * 100:.0f}%) | '
             f'{kk.median():.0f} m | {(kk >= 500).sum()}({(kk >= 500).mean() * 100:.0f}%) | {(g.cap_kumagaya.dropna() >= 50).sum()}({(g.cap_kumagaya.dropna() >= 50).mean() * 100:.0f}%) |')
M += ['', 'CAD らしい日(と南岸低気圧の日):', '', E[E.cad_day][['start', 'end', 'dur', 'choshi', 'mito', 'kumagaya', 'cap_mito', 'cap_kumagaya', 'n_mito', 'n_kumagaya']]
      .assign(start=lambda x: x.start.dt.strftime('%Y-%m-%d %H'), end=lambda x: x.end.dt.strftime('%m-%d %H')).round(1).to_string(index=False), '',
      '銚子 6 m/s以上で、水戸の北風の層が500 m以上の事例:', '',
      E[E.strong & (E.mito >= 500)][['start', 'end', 'dur', 'choshi', 'mito', 'kumagaya', 'cap_mito', 'cap_kumagaya', 'cad_day']]
      .assign(start=lambda x: x.start.dt.strftime('%Y-%m-%d %H'), end=lambda x: x.end.dt.strftime('%m-%d %H')).round(1).to_string(index=False)]
open(f'{D}/ns_cad_profiler.md', 'w').write('\n'.join(M)); print('\n'.join(M))
