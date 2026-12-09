"""初期の大まかな集計(月別・時別頻度、気温変化、降水、2地点の対応)。

使い方: python3 stats.py <データフォルダ(out/data)> [<PNG出力先>]

【注意】このスクリプトは最初に作った簡易版で、内容の多くは後のスクリプトに置き換わっている。
    月別・時別頻度  → frequency.py(観測期間の正規化が正確)
    気温変化・降水   → temp_rain.py(3季節と気候値の比較を追加)
    2地点の対応      → 「調べなくてよい」との方針になったが、この中には対応の集計が残っている
    年数は羽田=約31.75年、成田=23年の固定値で割っているため、frequency.py の値とは少し異なる。

処理: 急変事例(*_events.csv)から次を求め、6パネル(うち1枚は空)の図と summary.md にまとめる。
    月別・時別頻度 / 気温変化のヒストグラム / 降水あり・なしの件数 / 羽田と成田の急変の時間差
出力: summary.png, summary.md
"""
import sys, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

O = sys.argv[1]
FIG = sys.argv[2] if len(sys.argv) > 2 else os.path.join(O, '..', 'figures')
os.makedirs(FIG, exist_ok=True)
try:
    import japanize_matplotlib  # noqa  (日本語フォントがあれば使う。なくても動く)
except Exception:
    pass

ev = {k: pd.read_csv(f'{O}/{k}_events.csv', parse_dates=['t']) for k in ['haneda', 'narita']}
lab = {'haneda': 'Haneda', 'narita': 'Narita'}
yrs = {'haneda': (2025 - 1994 + 0.75), 'narita': 23.0}   # 年あたりにするための年数(固定値)
lines = []
fig, ax = plt.subplots(2, 3, figsize=(16, 8))

for k, e in ev.items():
    e['month'] = e.t.dt.month; e['hour'] = e.t.dt.hour
    m = e.month.value_counts().reindex(range(1, 13), fill_value=0)   # 月別の件数
    h = e.hour.value_counts().reindex(range(24), fill_value=0)       # 時刻別の件数
    ax[0, 0].plot(range(1, 13), m.values / yrs[k], 'o-', label=lab[k])   # 月別(件/年)
    ax[0, 1].plot(range(24), h.values / yrs[k], 'o-', label=lab[k])      # 時別(件/年)
    ax[0, 2].hist(e.dtemp.dropna(), bins=np.arange(-8, 8.5, 1), alpha=.5, density=True, label=lab[k])
    r = e.rain_any.mean()                                                # 前後60分に降水があった割合
    lines += [f'## {lab[k]}', f'事例数 {len(e)} (年平均 {len(e) / yrs[k]:.1f})',
              f'気温変化(後-前30分平均): 平均 {e.dtemp.mean():.2f} ℃, 中央値 {e.dtemp.median():.2f}, '
              f'低下(<-1℃) {(e.dtemp < -1).mean() * 100:.0f}%, 上昇(>1℃) {(e.dtemp > 1).mean() * 100:.0f}%',
              f'前後1時間に降水あり: {r * 100:.0f}% (全期間の降水あり10分値割合の目安は別途)',
              f'風向差 平均 {e.dir_diff.mean():.0f}°, 180°近傍(>=157.5°) {(e.dir_diff >= 157.5).mean() * 100:.0f}%',
              f'急変後風速 平均 {e.after_ws.mean():.1f} m/s',
              '月別: ' + ', '.join(f'{i}月:{v}' for i, v in m.items()),
              '時別(JST): ' + ', '.join(f'{i}時:{v}' for i, v in h.items()), '']
for a, t in zip(ax.flat[:3], ['Monthly frequency (events/yr)', 'Hourly frequency (events/yr)',
                              'Temp change (after-before, C)']):
    a.set_title(t); a.legend()

# 降水の有無別の件数(前後60分)
for k, e in ev.items():
    ax[1, 0].bar([lab[k] + ' rain', lab[k] + ' no rain'], [(e.rain_any).sum(), (~e.rain_any).sum()])
ax[1, 0].set_title('Rain within +-1h')

# --- 2地点の対応(共通期間 2003年〜) ----------------------------------------
# 成田の各事例について、最も近い時刻の羽田の事例を探し、6時間以内なら時間差(分)を記録する。
h, n = ev['haneda'], ev['narita']
n0 = n[n.t >= pd.Timestamp('2003-01-01')]; h0 = h[h.t >= pd.Timestamp('2003-01-01')]
d = []
for t in n0.t:
    dt = (h0.t - t).dt.total_seconds() / 60            # 各羽田事例との時間差(分)。羽田 - 成田
    j = dt.abs().idxmin() if len(dt) else None         # 最も近い羽田事例
    if j is not None and abs(dt[j]) <= 360:
        d.append(dt[j])                                # 負 = 羽田が先
d = np.array(d)
ax[1, 1].hist(d / 60, bins=np.arange(-6, 6.5, 0.5)); ax[1, 1].set_title('Haneda - Narita onset (h), pairs within 6h')
lines += ['## 2地点対応(共通期間2003-)',
          f'成田事例 {len(n0)} 件のうち羽田に±6h以内の事例あり: {len(d)} ({len(d) / len(n0) * 100:.0f}%)',
          f'  ±1h以内 {(abs(d) <= 60).sum()} 件, ±3h以内 {(abs(d) <= 180).sum()} 件',
          f'  時間差(羽田-成田) 中央値 {np.median(d):.0f} 分' if len(d) else '']
ax[1, 2].axis('off')    # 6枚目は使わない
plt.tight_layout(); plt.savefig(f'{FIG}/summary.png', dpi=110)
open(f'{O}/summary.md', 'w').write('\n'.join(lines)); print('\n'.join(lines))
