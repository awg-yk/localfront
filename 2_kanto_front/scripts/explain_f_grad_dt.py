"""温度傾度(ならす前)と前線形成関数 F のどちらが、線をはさむ2地点の気温差を決めているかの図(2026-12-29、ユーザーの質問「温度傾度 上位20%に相当するF値はどこか」)。
点の表は explain_f_vs_dt.py の出力(下限0の線と交わる隣どうしの組)。色 = その範囲の組のうち、気温差が5 ℃以上の割合(20組以上ある所だけ)。
使い方: python3 explain_f_grad_dt.py <点の表.csv.gz> <出力.png>"""
import sys
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.family': 'IPAPGothic', 'font.size': 14, 'axes.edgecolor': '#b5b5b5', 'xtick.color': '#555', 'ytick.color': '#555', 'axes.spines.top': False, 'axes.spines.right': False})
Z = pd.read_csv(sys.argv[1]).dropna(subset=['grad0', 'F']); ok = Z.dT >= 5 - 1e-9; x, y = np.arange(0, 51, 2.), np.geomspace(.1, 50, 23); n = np.histogram2d(Z.grad0, Z.F, (x, y))[0]; k = np.histogram2d(Z.grad0[ok], Z.F[ok], (x, y))[0]
fig, a = plt.subplots(figsize=(11, 8)); fig.subplots_adjust(left=.085, right=1.0, top=.84, bottom=.095); C = LinearSegmentedColormap.from_list('b', ['#e4effb', '#8fbdf0', '#257de0', '#0d3f7d']); q = a.pcolormesh(x, y, np.where(n >= 20, k / np.maximum(n, 1) * 100, np.nan).T, cmap=C, vmin=0, vmax=100, edgecolors='white', lw=.4); a.set_yscale('log'); a.set_yticks([.1, .3, 1, 3, 10, 30], ['0.1', '0.3', '1', '3', '10', '30']); a.minorticks_off(); a.set_xlim(0, 50); a.set_ylim(.1, 50)
a.axvline(13, color='#d1480b', lw=2); a.axhline(1, color='#191919', lw=1.8); a.text(13.4, 41, '温度傾度 上位20%(13.0)', color='#191919', fontsize=13); a.text(49.6, 1.06, 'F = 1', ha='right', fontsize=13)
for (g, f), (u, v) in {(0, 0): (1, .16), (1, 0): (27, .16), (0, 1): (1, 8), (1, 1): (36, 2.2)}.items():
    m = ((Z.grad0 >= 13) == bool(g)) & ((Z.F >= 1) == bool(f)); a.text(u, v, f'5 ℃以上 {ok[m].mean() * 100:.0f}%\n(全体の{m.mean() * 100:.0f}%の組)', fontsize=15, color='#191919', bbox=dict(fc='white', ec='#b5b5b5', alpha=.93, pad=5))
a.set_xlabel('線と交わる所の温度傾度(ならす前、℃/100 km)'); a.set_ylabel('線と交わる所の F(℃/100 km/時、対数目盛)'); c = fig.colorbar(q, ax=a, pad=.015, aspect=35); c.set_label('気温差5 ℃以上の組の割合(%)'); c.outline.set_visible(False)
fig.text(.03, .945, '5 ℃以上の気温差があるかどうかは、F より温度傾度でほぼ決まる', fontsize=20, color='#191919'); fig.text(.03, .895, f'F の下限を0にして引いた線と交わる、隣どうしの2地点 {len(Z):,}組(前の351事例の期間中)。色は20組以上ある所だけ', fontsize=13, color='#555'); fig.savefig(sys.argv[2], dpi=130, facecolor='white')
