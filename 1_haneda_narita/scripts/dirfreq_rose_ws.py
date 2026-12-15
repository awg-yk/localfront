"""風速条件(>=5, >=10 m/s)付きの風向頻度の風配図。

使い方: python3 dirfreq_rose_ws.py <データフォルダ(out/data)> [<PNG出力先>]

対象: 急変事例ではなく、**全期間のすべての10分値**のうち、10分平均風速が閾値以上のもの。
    風向と風速の両方が得られている観測だけを使う(静穏・欠測を除く)。
    各方位の値 = (その方位で風速が閾値以上の観測数) ÷ (その期間の全観測数) × 100 (%)
    ※分母は「強風の観測数」ではなく「その期間の全観測数」。
      つまり「全体のうち何%が、その方位の強風か」を表す(全方位の合計 = 強風の出現割合)。
    行 = 風速条件(上段 5 m/s以上、下段 10 m/s以上)、列 = 全期間 / MAM / JJA / SON / DJF。
    放射軸の最大値は、同じ行(同じ風速条件)の5枚で共通。
出力: dirfreq_rose_ws_haneda.png, dirfreq_rose_ws_narita.png, dirfreq_rose_ws.md(数値)
"""
import sys, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

O = sys.argv[1]
FIG = sys.argv[2] if len(sys.argv) > 2 else os.path.join(O, '..', 'figures')
os.makedirs(FIG, exist_ok=True)

LAB = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE', 'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW']
SEAS4 = {'MAM': [3, 4, 5], 'JJA': [6, 7, 8], 'SON': [9, 10, 11], 'DJF': [12, 1, 2]}   # 表示順は春夏秋冬
th = np.deg2rad(np.arange(16) * 22.5)    # 各方位の棒を置く角度(rad)
THR = [5, 10]                            # 風速の閾値(m/s)
L = []                                   # md に書き出す数値

for name in ['haneda', 'narita']:
    df = pd.read_pickle(f'{O}/{name}_clean.pkl')
    d = df.dropna(subset=['wdir', 'ws'])                 # 風向・風速の両方がある観測だけ
    k = (d.wdir / 22.5).round().astype(int) % 16         # 風向を16方位の番号に丸める
    # 5つの集合: 全期間と4季節(観測時刻の月で季節を決める)
    sets = [('All', np.ones(len(d), bool))] + [(s, d.index.month.isin(ms)) for s, ms in SEAS4.items()]

    fig, axs = plt.subplots(2, 5, figsize=(25, 10.5), subplot_kw=dict(projection='polar'))
    for r, t in enumerate(THR):
        strong = (d.ws >= t).values                      # 風速が閾値以上の観測
        # 各集合・各方位の割合(%): 分子=強風の観測数、分母=その集合の全観測数
        P = [np.bincount(k[m & strong], minlength=16) / m.sum() * 100 for _, m in sets]
        rmax = max(p.max() for p in P) * 1.1             # 同じ行の5枚で軸をそろえる

        for c, ((lab, m), p) in enumerate(zip(sets, P)):
            ax = axs[r, c]
            ax.bar(th, p, width=np.deg2rad(20), color='#cc6633' if t == 10 else '#557799', alpha=.9)
            ax.set_theta_zero_location('N'); ax.set_theta_direction(-1)
            ax.set_ylim(0, rmax)
            ax.set_xticks(th[::2]); ax.set_xticklabels(LAB[::2], fontsize=9)
            ax.tick_params(axis='y', labelsize=7)
            n = (m & strong).sum()                       # 強風の観測数
            ax.set_title(f'{name}: {lab}, ws>={t} m/s\n(n={n:,}, {n / m.sum() * 100:.1f}% of obs)',
                         fontsize=10, pad=14)
            # 割合の大きい上位4方位を数値として記録
            L.append(f'{name} {lab} ws>={t}: n={n} ({n / m.sum() * 100:.1f}%), 上位: ' +
                     ', '.join(f'{LAB[i]}:{p[i]:.2f}' for i in np.argsort(p)[::-1][:4]))

    fig.suptitle(f'{name}: wind rose for strong winds (% of all 10-min obs in each period, 16 points, from-direction)')
    fig.tight_layout(h_pad=4, rect=[0, 0, 1, 0.95])
    fig.savefig(f'{FIG}/dirfreq_rose_ws_{name}.png', dpi=90); plt.close(fig)

open(f'{O}/dirfreq_rose_ws.md', 'w').write('\n'.join(L)); print('\n'.join(L))
