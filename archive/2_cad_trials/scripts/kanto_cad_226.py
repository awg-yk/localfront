"""226事例(上位5%・50 km・風の差2 m/s・6時間以上)から、CAD の事例を選び直す。

条件(2026-12-21 に決めたものをそのまま使う):
  - 等圧線の条件: 事例の間の平均の地衡風(12官署の海面気圧に当てはめた平面の傾きから求めた、等圧線に沿う風。
    slp_gradient_hourly.csv)が北東(22.5〜67.5°)で、14.8 m/s 以上(11〜3月の全時刻の上位10%)
  - 内陸の気圧の高まり: 事例の間の平均の I(slp_wide_hourly.csv の inland。関東の外の21官署で決めた広い範囲の
    気圧の面より、前橋・熊谷・宇都宮・秩父が平均で何 hPa 高いか)が 0.5 hPa 以上
以前は「南北向きの線の124事例(3時間以上)」から選んでいたが、風の条件に東風成分を加えたので、
CAD の線も基本の事例に入るようになった。そこで基本の226事例すべてに同じ条件を当てはめる。
出力: <data>/cad_events_226.csv(226事例すべての地衡風・I と判定)、<data>/cad_226_summary.md
使い方: python3 kanto_cad_226.py <data>
"""
import sys
import numpy as np, pandas as pd

D = sys.argv[1]
GS_THR, I_THR = 14.8, 0.5
H = pd.read_csv(f'{D}/slp_gradient_hourly.csv', parse_dates=['time'], index_col='time')
W = pd.read_csv(f'{D}/slp_wide_hourly.csv', parse_dates=['time'], index_col='time')
E = pd.read_csv(f'{D}/nm_events_base.csv', parse_dates=['start', 'end'])
NE = lambda d: (d >= 22.5) & (d < 67.5)
SEC = ['北', '北東', '東', '南東', '南', '南西', '西', '北西']
rows = []
for r in E.itertuples():
    x = H.loc[r.start:r.end]; u, v = x.ug.mean(), x.vg.mean()        # 地衡風はベクトル平均
    rows.append(dict(start=r.start, end=r.end, dur=r.dur, gs=np.hypot(u, v), gd=np.degrees(np.arctan2(-u, -v)) % 360,
                     I=W.loc[r.start:r.end].inland.mean()))
C = pd.DataFrame(rows)
C['gsec'] = [SEC[int(((d + 22.5) % 360) // 45)] for d in C.gd]
C['iso'] = NE(C.gd) & (C.gs >= GS_THR)
C['cad'] = C.iso & (C.I >= I_THR)
# 以前の CAD 14事例(南北向きの線、3時間以上)との対応
old = pd.read_csv(f'{D}/cad_events_final.csv', parse_dates=['start', 'end']); old = old[old.cad_I]
C['in_old'] = [((old.start <= b) & (old.end >= a)).any() for a, b in zip(C.start, C.end)]
C.assign(start=C.start.dt.strftime('%Y-%m-%d %H'), end=C.end.dt.strftime('%Y-%m-%d %H')).round(2) \
 .to_csv(f'{D}/cad_events_226.csv', index=False)
old['in_226'] = [((C.start <= b) & (C.end >= a)).any() for a, b in zip(old.start, old.end)]
c = C[C.cad]
L = ['# CAD の事例(226事例から選び直し)', '',
     f'条件: 事例の平均の地衡風が北東で {GS_THR} m/s 以上、かつ内陸の気圧の高まり I が {I_THR} hPa 以上。', '',
     f'- 226事例のうち 等圧線の条件 {C.iso.sum()}、両方 **{len(c)}事例**(1冬あたり {len(c) / 16:.1f})。I だけ満たす {((C.I >= I_THR) & ~C.iso).sum()}。',
     f'- 地衡風の向き(226事例): ' + '、'.join(f'{s} {(C.gsec == s).sum()}' for s in SEC),
     f'- 以前の CAD 14事例のうち226事例に入る(6時間以上続く): {old.in_226.sum()}。入らない {(~old.in_226).sum()}事例の継続時間: '
     + '、'.join(f'{d}h' for d in old[~old.in_226].dur), '',
     '## 選んだ事例', '',
     c[['start', 'end', 'dur', 'gs', 'gd', 'I', 'in_old']].assign(start=lambda z: z.start.dt.strftime('%Y-%m-%d %H'),
       end=lambda z: z.end.dt.strftime('%m-%d %H')).round(2).to_string(index=False), '',
     '## 等圧線の条件を満たすが I が足りない事例', '',
     C[C.iso & ~C.cad][['start', 'dur', 'gs', 'gd', 'I']].assign(start=lambda z: z.start.dt.strftime('%Y-%m-%d %H')).round(2).to_string(index=False), '',
     '## 以前の CAD 14事例との対応', '',
     old[['start', 'dur', 'gs', 'I', 'in_226']].assign(start=lambda z: z.start.dt.strftime('%Y-%m-%d %H')).to_string(index=False)]
open(f'{D}/cad_226_summary.md', 'w').write('\n'.join(L)); print('\n'.join(L))
