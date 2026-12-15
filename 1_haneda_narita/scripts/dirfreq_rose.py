"""条件を含めない全10分値の風向頻度の風配図(16方位、%、風が吹いてくる向き)。

使い方: python3 dirfreq_rose.py <データフォルダ(out/data)> [<PNG出力先>]

対象: 急変事例ではなく、**全期間のすべての10分値**(静穏と欠測を除く)。
    各方位の値 = その方位の観測数 ÷ 風向が得られた観測の総数 × 100 (%)
    列 = 全期間 / MAM / JJA / SON / DJF(観測時刻の月で分ける)。上段=羽田、下段=成田。
    放射軸の最大値は、同じ地点の5枚で共通(羽田と成田では別)。
出力: dirfreq_rose.png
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

fig, axs = plt.subplots(2, 5, figsize=(25, 10.5), subplot_kw=dict(projection='polar'))
for r, name in enumerate(['haneda', 'narita']):
    df = pd.read_pickle(f'{O}/{name}_clean.pkl')
    d = df.dropna(subset=['wdir'])                       # 風向のある観測だけ(静穏・欠測を除く)
    k = (d.wdir / 22.5).round().astype(int) % 16         # 風向を16方位の番号(0=N ... 15=NNW)に丸める

    # 5つの集合: 全期間と4季節(boolean マスク。観測時刻の月で季節を決める)
    sets = [('All', np.ones(len(d), bool))] + [(s, d.index.month.isin(ms)) for s, ms in SEAS4.items()]
    # 各集合で、16方位それぞれの割合(%)を求める(分母はその集合の風向ありの観測数)
    P = [np.bincount(k[m], minlength=16) / m.sum() * 100 for _, m in sets]
    rmax = max(p.max() for p in P) * 1.1                 # 同じ地点の5枚で軸の最大値をそろえる

    for c, ((lab, m), p) in enumerate(zip(sets, P)):
        ax = axs[r, c]
        ax.bar(th, p, width=np.deg2rad(20), color='#557799', alpha=.9)
        ax.set_theta_zero_location('N'); ax.set_theta_direction(-1)   # 北を上、時計回り
        ax.set_ylim(0, rmax)
        ax.set_xticks(th[::2]); ax.set_xticklabels(LAB[::2], fontsize=9)   # 方位ラベルは1つおき
        ax.tick_params(axis='y', labelsize=7)
        ax.set_title(f'{name}: {lab} (n={m.sum():,})', fontsize=11, pad=14)

fig.suptitle('Wind rose of all 10-min observations (% , 16 points, from-direction)')
fig.tight_layout(h_pad=3.5, rect=[0, 0, 1, 0.95]); fig.savefig(f'{FIG}/dirfreq_rose.png', dpi=90)
