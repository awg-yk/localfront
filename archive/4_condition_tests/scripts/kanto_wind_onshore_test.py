"""風の条件に東西の成分を加える試し(CAD の前線も同じ条件で拾えるか)。

今の条件: dv = 南風成分の差(暖かい側 − 冷たい側) ≥ 2 m/s。暖かい側が南風のときしか差が出ず、暖かい側が東風の CAD の前線を拾えない。
試した条件(線ごと、上位5%・50 km以上の線 = ew_warm_lines.csv):
  de = 東風成分の差(暖かい側 − 冷たい側) = cu − wu(東風成分 = −u)
  「dv ≥ 2 または de ≥ x」= 暖かい側の風が冷たい側より、南風か東風の成分で x m/s 以上強い。関東では南と東が海なので、
  「暖かい側に海から吹き込む風が強い」という意味になる。
比べるために、線の向きによらない量(conv = 線に直角な収束、along = 線に沿った低気圧性のシアー、d45 = (conv + along)/√2)も見た
(nm_runs_wind.npz、kanto_wind_rule.py と同じ作り方)。
出力: <data>/wind_onshore_test.md
使い方: python3 kanto_wind_onshore_test.py <data>
"""
import sys
import numpy as np, pandas as pd
from kanto_grid_cells import event_spans

D = sys.argv[1]
L = pd.read_csv(f'{D}/ew_warm_lines.csv', parse_dates=['t']); L['de'] = L.cu - L.wu
IDX = pd.date_range('2009-11-01 01:00', '2025-04-01 00:00', freq='h'); INW = IDX.month.isin([11, 12, 1, 2, 3])
ev = lambda sel: pd.DataFrame(event_spans(pd.Series(IDX.isin(L[sel].t.unique()) & INW, index=IDX), 3, 1), columns=['start', 'end'])
ov = lambda A, B: np.array([((B.start <= b) & (B.end >= a)).any() for a, b in zip(A.start, A.end)])
lab = pd.read_csv(f'{D}/front_event_labels.csv'); lab = lab[lab.date.str.len() == 10]
days = lambda E: {d.strftime('%Y-%m-%d') for a, b in zip(E.start, E.end) for d in pd.date_range(a.normalize(), b.normalize())}
cad = pd.read_csv(f'{D}/cad_events_final.csv', parse_dates=['start', 'end']); cad = cad[cad.cad_I]
H = pd.read_csv(f'{D}/slp_wide_hourly.csv', index_col=0, parse_dates=True)
G = pd.read_csv(f'{D}/slp_gradient_hourly.csv', index_col=0, parse_dates=True)
now = ev(L.dv >= 2)
M = ['# 風の条件に東西の成分を加える試し(上位5%・50 km以上・3時間以上、16冬の11〜3月)', '',
     '| 条件 | 事例 | 今の事例に足される | そのうち夜(18〜5時)に始まる | 目視の前線の日 | 前線でない日 | CAD 14事例を含む |', '|---|---|---|---|---|---|---|']
for name, sel in [('dv ≥ 2(今)', L.dv >= 2), ('de ≥ 2 だけ', L.de >= 2)] + [(f'dv ≥ 2 または de ≥ {x}', (L.dv >= 2) | (L.de >= x)) for x in (2, 2.5, 3)]:
    E = ev(sel); d = days(E); new = E[~ov(E, now)]
    M.append(f'| {name} | {len(E)} | {len(new)} | {((new.start.dt.hour >= 18) | (new.start.dt.hour < 6)).mean() * 100:.0f}% | '
             f'{sum(x in d for x in lab[lab.label == "front"].date)}/11 | {sum(x in d for x in lab[lab.label == "not_front"].date)}/7 | {ov(cad, E).sum()}/14 |')
E = ev((L.dv >= 2) | (L.de >= 2)); new = E[~ov(E, now)].reset_index(drop=True)
new['I'] = [H.loc[a:b].inland.mean() for a, b in zip(new.start, new.end)]
ug = np.array([G.loc[a:b].ug.mean() for a, b in zip(new.start, new.end)]); vg = np.array([G.loc[a:b].vg.mean() for a, b in zip(new.start, new.end)])
gs, gd = np.hypot(ug, vg), (np.degrees(np.arctan2(-ug, -vg)) + 360) % 360
dur = ((new.end - new.start) / pd.Timedelta('1h') + 1)
x = L[(L.de >= 2) & (L.dv < 2)]
M += ['', f'「dv ≥ 2 または de ≥ 2」で足される {len(new)} 事例: 継続の中央値 {dur.median():.0f} 時間(6時間以上 {(dur >= 6).sum()})、'
      f'I ≥ 0.5 hPa {(new.I >= 0.5).sum()}、CAD の条件(北東の地衡風 ≥ 14.8 m/s かつ I ≥ 0.5) {int(((gd >= 22.5) & (gd <= 67.5) & (gs >= 14.8) & (new.I >= 0.5)).sum())}。',
      f'東風成分の差だけで足される線: 線の向きの中央値 {x.az.median():.0f}°(0° = 南北向き)、経度の中央値 {x.lon.median():.2f}°E、暖かい側の風 '
      + '、'.join(f'{k} {v}' for k, v in x.warm.value_counts().items()) + '。', '',
      '参考(nm_runs_wind.npz): 線の向きによらない d45 = (収束 + 低気圧性のシアー)/√2 ≥ 2 は、今の357事例のうち93事例を落とし、目視の前線の日 7/11。'
      '今の南風成分の条件のよさを保てないので採らない。']
open(f'{D}/wind_onshore_test.md', 'w').write('\n'.join(M)); print('\n'.join(M))
