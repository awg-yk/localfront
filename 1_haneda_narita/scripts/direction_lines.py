"""急変の前後±30分の風向の変化を、事例ごとに1本の線で描く(5 m/s版の事例のみ)。

使い方: python3 direction_lines.py <データフォルダ(out/data)> [<PNG出力先>]
出力: direction_lines.png

定義:
    基準 = 既定は急変の開始点 i(急変後の窓の最初の点)の風向。縦軸 = 各時刻の風向 - 基準(度)。
    環境変数 REF=-1 を付けると、基準を開始点の10分前(i-1。急変前の窓の最後の点)の風向にする(図は direction_lines_ref-10.png)。
    横軸 = 開始点からの時間(-30〜+30分、10分ごとの7点: i-3 〜 i+3)。
    差は -180〜+180° に折り返す。正 = 時計回り(風向の数値が増える向き)に変化、負 = 反時計回り。
    風向が欠測(静穏を含む)の点は線を切る。10分値の風向は16方位(22.5°刻み)なので、線は22.5°の整数倍の値を結ぶ。
    1事例 = 1本の細い線(透明度つき)。重なりが濃いほど、同じ変化をした事例が多い。
    (正負が混ざるので、中央値などの代表線は引かない)
"""
import sys, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

O = sys.argv[1]
FIG = sys.argv[2] if len(sys.argv) > 2 else os.path.join(O, '..', 'figures')
os.makedirs(FIG, exist_ok=True)
REF = int(os.environ.get('REF', '0'))                   # 基準にする点: 開始点からのずれ(点)。0=開始点、-1=10分前
SUF = '' if REF == 0 else f'_ref{REF * 10}'
K = 3                                                  # 前後の点数(3点=30分)
OFF = np.arange(-K, K + 1)                             # 開始点からのずれ(点)
T = OFF * 10                                           # 分

fig, axs = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
for ax, name in zip(axs, ['haneda', 'narita']):
    ev = pd.read_csv(f'{O}/{name}_events.csv', parse_dates=['t'])
    df = pd.read_pickle(f'{O}/{name}_clean.pkl')
    wd = df.wdir.values
    idx = df.index.get_indexer(ev.t)                   # 各事例の開始点の位置
    rows = []
    for i in idx:
        if i - K < 0 or i + K >= len(wd):
            continue
        seg = wd[i - K:i + K + 1]
        ref = wd[i + REF]                              # 基準 = 開始点(REF=0)または10分前(REF=-1)の風向
        rows.append((seg - ref + 180) % 360 - 180)     # -180〜+180° に折り返した差
    M = np.array(rows, float)                          # 事例数 × 7点
    for line in M:
        ax.plot(T, line, color='#335577', alpha=0.06, lw=1)
    ax.axvline(0, color='k', lw=.8, ls=':')
    ax.set_xticks(T); ax.set_xlim(-30, 30); ax.set_ylim(-190, 190); ax.set_yticks(np.arange(-180, 181, 45))
    ax.set_xlabel('minutes from the start of the wind shift (0 = start point)')
    if name == 'haneda': ax.set_ylabel('wind direction - reference direction (deg)\n(+ = clockwise)')
    ax.set_title(f'{name}: {len(M)} events (one line = one event)', fontsize=11)
fig.suptitle('wind direction relative to the direction ' + ('at the start point' if REF == 0 else f'{-REF * 10} min before the start point') + ' of each shift (>= 5 m/s events)', fontsize=10, y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(f'{FIG}/direction_lines{SUF}.png', dpi=90)
