"""関東の周りの気象官署(21地点)で「広い範囲の気圧の形」を求め、関東の官署がそこからどれだけ高いかで気圧の尾根(CAD)を数値で判定する。

【考え】 関東12官署だけに平面を当てはめると、大きな気圧の傾きと関東の尾根を分けられなかった(kanto_slp_ridge.py)。
  そこで、関東の外の官署だけで背景の気圧の面を決め、関東の官署の「背景からのずれ」を尾根とみなす。
【手順】(毎時、11〜3月、2009/10〜2024/25)
  1. 背景: 関東の外の21官署(東北南部・日本海側・甲信・東海・伊豆諸島)の海面気圧に、二次曲面
     p = a + b x + c y + d x^2 + e xy + f y^2 (x, y は東西・南北の距離 km)を最小二乗で当てはめる(18地点以上そろった時刻)。
  2. 各官署のずれ = 観測 − 背景の面の値。
  3. 地点ごとの癖を除く: 海面気圧への換算の誤差などで、ずれには地点ごとのいつもの偏りがある。全時刻の中央値を引く。
  4. 内陸の高まり I = 内陸の4官署(前橋・熊谷・宇都宮・秩父)のずれの平均(hPa)。これを尾根の強さとして使う。
     比べるために R = I − 海岸の3官署(銚子・勝浦・館山)のずれの平均 も出す。天気図の判定と比べると I のほうがよく分けられた
     (尾根あり19事例・なし6事例で、ありの方が大きい組の割合 I 0.93、R 0.84)。海岸のずれは、大きな気圧の傾きの一部が入りやすい。
出力: <data>/slp_wide_hourly.csv(時刻ごとの R、内陸・海岸のずれ、当てはめの誤差)、<data>/slp_wide_ridge.md、
      <data>/cad_events_final.csv(124事例の I と、CAD の最終の条件 cad_I = 等圧線の条件 かつ I ≥ 0.5 hPa)、
      <figures>/6_cad/slp_wide_ridge_check.png(天気図の判定との比較)
使い方: python3 kanto_slp_wide_ridge.py <data> <figures>
"""
import sys, math
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

D, Fg = sys.argv[1:3]
KX, KY = 111.2 * math.cos(math.radians(36)), 111.2
OUT = {'仙台': (38.262, 140.897), '山形': (38.255, 140.345), '福島': (37.758, 140.470), '白河': (37.132, 140.215),
       '小名浜': (36.947, 140.903), '大島': (34.748, 139.362), '八丈島': (33.122, 139.778), '長野': (36.662, 138.192),
       '甲府': (35.667, 138.553), '三島': (35.113, 138.925), '網代': (35.045, 139.092), '静岡': (34.975, 138.403),
       '浜松': (34.753, 137.712), '御前崎': (34.603, 138.213), '石廊崎': (34.603, 138.842), '名古屋': (35.167, 136.965),
       '伊良湖': (34.628, 137.093), '新潟': (37.893, 139.018), '高田': (37.107, 138.247), '富山': (36.708, 137.202),
       '三宅島': (34.119, 139.521)}
KAN = {'水戸': (36.380, 140.467), 'つくば（館野）': (36.057, 140.125), '宇都宮': (36.548, 139.868), '前橋': (36.405, 139.060),
       '熊谷': (36.150, 139.380), '秩父': (35.992, 139.077), '東京': (35.692, 139.750), '銚子': (35.738, 140.857),
       '千葉': (35.602, 140.103), '勝浦': (35.150, 140.320), '館山': (34.987, 139.865), '横浜': (35.438, 139.652)}
INL, CST = ['前橋', '熊谷', '宇都宮', '秩父'], ['銚子', '勝浦', '館山']

P = pd.read_csv(f'{D}/slp_hourly.csv.gz', index_col=0, parse_dates=True)
Q = pd.read_csv(f'{D}/slp_hourly_surround.csv.gz', index_col=0, parse_dates=True)
idx = Q.index[Q.index.month.isin([11, 12, 1, 2, 3])]
A = pd.concat([Q.reindex(idx), P.reindex(idx)[list(KAN) + ['三宅島']]], axis=1)
xy = lambda d: np.array([[(lo - 140) * KX, (la - 36) * KY] for la, lo in d.values()])
xo, xk = xy(OUT), xy(KAN)
basis = lambda x: np.c_[np.ones(len(x)), x[:, 0], x[:, 1], x[:, 0] ** 2, x[:, 0] * x[:, 1], x[:, 1] ** 2] / [1, 100, 100, 1e4, 1e4, 1e4]
Bo, Bk = basis(xo), basis(xk)
Vo, Vk = A[list(OUT)].values, A[list(KAN)].values
Ro = np.full(Vo.shape, np.nan); Rk = np.full(Vk.shape, np.nan)
for i in range(len(idx)):
    m = ~np.isnan(Vo[i])
    if m.sum() < 18: continue
    c, *_ = np.linalg.lstsq(Bo[m], Vo[i, m], rcond=None)
    Ro[i] = Vo[i] - Bo @ c; Rk[i] = Vk[i] - Bk @ c
Ro, Rk = pd.DataFrame(Ro, idx, list(OUT)), pd.DataFrame(Rk, idx, list(KAN))
bias = Rk.median()
Ra = Rk - bias
H = pd.DataFrame({'inland': Ra[INL].mean(axis=1, skipna=False), 'coast': Ra[CST].mean(axis=1, skipna=False),
                  'fit_rms': np.sqrt((Ro ** 2).mean(axis=1))})
H['R'] = H.inland - H.coast
H.round(2).to_csv(f'{D}/slp_wide_hourly.csv', index_label='time')

# 天気図の判定・事例との比較
J = pd.read_csv(f'{D}/cad_chart_labels.csv', parse_dates=['start']).merge(
    pd.read_csv(f'{D}/cad_isobar_events.csv', parse_dates=['start', 'end'])[['start', 'end']], on='start')
ev = lambda a, b: H.loc[a:b]
for c in ('inland', 'R'): J[c] = [ev(a, b)[c].mean() for a, b in zip(J.start, J.end)]
J['inland_max'] = [ev(a, b).inland.max() for a, b in zip(J.start, J.end)]
N = pd.read_csv(f'{D}/ns_cad_profiler.csv', parse_dates=['start', 'end'])
N['inland'] = [ev(a, b).inland.mean() for a, b in zip(N.start, N.end)]
r = H.inland.dropna(); q = r.quantile([.5, .75, .9, .95, .99])
# CAD の最終の条件: 等圧線の条件(北東の地衡風 ≥ 14.8 m/s、kanto_cad_isobar.py)に、内陸の高まり I ≥ I_THR を加える
I_THR = 0.5
C = pd.read_csv(f'{D}/cad_isobar_events.csv', parse_dates=['start', 'end'])
C['I'] = [ev(a, b).inland.mean() for a, b in zip(C.start, C.end)]
C['cad_I'] = C.cad & (C.I >= I_THR)
C.assign(start=C.start.dt.strftime('%Y-%m-%d %H'), end=C.end.dt.strftime('%Y-%m-%d %H'))[
    ['start', 'end', 'dur', 'gs', 'gd', 'gsec', 'cad', 'I', 'cad_I']].round(2).to_csv(f'{D}/cad_events_final.csv', index=False)
y_, n_ = J[J.ridge == 'あり'], J[J.ridge == 'なし']
auc = lambda c: np.mean([(a > b) + 0.5 * (a == b) for a in y_[c] for b in n_[c]])
L = ['# 関東の周りの官署で背景の気圧の面を決め、関東の尾根を数値で判定する', '',
     f'時刻数 {len(r)}(11〜3月、2009/10〜2024/25)。背景の面の当てはめの誤差(関東の外の21官署の二乗平均) 中央値 {H.fit_rms.median():.2f} hPa',
     '', '地点ごとのいつものずれ(全時刻の中央値、hPa。尾根の計算ではこれを引く):', '',
     ' '.join(f'{k} {v:+.2f}' for k, v in bias.round(2).items()), '',
     '内陸の高まり I(内陸4官署のずれの平均、hPa)の全時刻の分布: ' + '、'.join(f'{int(k*100)}% {v:.2f}' for k, v in q.items()), '',
     '## 天気図の判定との比較(事例の時間の平均)', '',
     f'尾根ありの事例の値が尾根なしより大きい組の割合: I {auc("inland"):.2f}、R(内陸 − 海岸) {auc("R"):.2f}', '']
for g, s in J.groupby('ridge'):
    L.append(f'- 尾根 {g}: {len(s)}事例、I の中央値 {s.inland.median():.2f}、範囲 {s.inland.min():.2f}〜{s.inland.max():.2f} hPa')
L += ['', '最終の判断(cad_judged)ごと:', '']
for g, s_ in J.groupby('cad_judged'):
    L.append(f'- {g}: {len(s_)}事例、I の中央値 {s_.inland.median():.2f}、I ≥ 0.5 hPa は {int((s_.inland >= 0.5).sum())}事例')
L += ['', '事例ごと:', '', J[['vid', 'grp', 'start', 'ridge', 'cad_judged', 'pattern', 'gs', 'inland', 'inland_max', 'R']].round(2).to_string(index=False), '']
for th in (0.5, 0.75, 1.0, 1.5):
    L.append(f'- I ≥ {th} hPa: 尾根あり {int((y_.inland >= th).sum())}/{len(y_)}、尾根なし {int((n_.inland >= th).sum())}/{len(n_)}、'
             f'南北向きの線124事例 {int((N.inland >= th).sum())}、全時刻の {(r >= th).mean() * 100:.1f}%')
L += ['', '気圧配置ごとの I の中央値: ' + '、'.join(f'{k} {v:.2f}' for k, v in J.groupby('pattern').inland.median().round(2).items())]
Jc = J.merge(C[['start', 'cad_I']], on='start', how='left')
L += ['', f'## CAD の最終の条件(等圧線の条件 + I ≥ {I_THR} hPa)', '',
      f'- 南北向きの線124事例のうち: 等圧線の条件 {int(C.cad.sum())}、そのうち I も満たす {int(C.cad_I.sum())}。'
      f'I だけ満たす(等圧線の条件は外れる) {int((~C.cad & (C.I >= I_THR)).sum())}',
      '- 等圧線の条件で選んだ20事例を最終の判断ごとに: ' + '、'.join(
          f'{g} {int(s_.cad_I.sum())}/{len(s_)}' for g, s_ in Jc[Jc.grp == '選んだ'].groupby('cad_judged')) + '(条件を満たす数/事例数)',
      '', '最終の条件で選ばれる事例:', '',
      C[C.cad_I][['start', 'end', 'dur', 'gs', 'I']].round(2).to_string(index=False)]
open(f'{D}/slp_wide_ridge.md', 'w').write('\n'.join(L)); print('\n'.join(L))

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
b = np.arange(-2, 4.01, 0.125)
ax[0].hist(r, bins=b, color='#999', density=True, label='all Nov-Mar hours')
ax[0].hist(N.inland.dropna(), bins=b, histtype='step', lw=2, color='#2a6fdb', density=True, label='124 N-S line events (event mean)')
ax[0].set_xlabel('inland excess I over the wide-area background (hPa)'); ax[0].set_ylabel('density'); ax[0].legend(fontsize=8)
ax[0].set_title('Distribution of I')
for k, (g, c) in enumerate((('あり', '#c0392b'), ('なし', '#2a6fdb'), ('判断できない', '#888'))):
    s = J[J.ridge == g]
    ax[1].scatter(s.gs, s.inland, c=c, s=40, label={'あり': 'ridge on chart', 'なし': 'no ridge', '判断できない': 'unclear'}[g])
ax[1].set_xlabel('geostrophic wind from Kanto 12 stations (m/s)'); ax[1].set_ylabel('I, event mean (hPa)')
ax[1].set_title('CAD candidates vs weather-chart check'); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig(f'{Fg}/6_cad/slp_wide_ridge_check.png', dpi=100)
