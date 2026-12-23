"""図: 事例の判定を「藤部 (1992) の流れ込みの風 5 m/s 以上 + 前線形成関数の線、6時間以上(総観規模の前線の形を除く)」にしたとき、加わる事例と消える事例から無作為に選んだ10事例ずつ。事例の表は kanto_fujibe_inflow_test.py が書く(new_inflow.pkl、lost_inflow.pkl)。
使い方(2_kanto_front/scripts で): PYTHONPATH=. python3 <このファイル> <hourly.pkl> <stations.csv> <data> <事例の表のフォルダ> <出力.png>"""
import sys, pickle
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams['font.family'] = 'IPAGothic'
import kanto_grid as K, kanto_front_line as FL, kanto_profile_runs as PR
from kanto_common import load_stations
A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); nm = [n for n in S if n in A]; xy = K.station_xy(S, nm); mask = K.make_mask(xy); th = PR.threshold(sys.argv[3]); P = sys.argv[4]; lon, lat = K.GX / K.KX + 140, K.GY / K.KY + 36
fig, ax = plt.subplots(4, 5, figsize=(18, 17.6)); la = np.array([S[n][0] for n in nm]); lo = np.array([S[n][1] for n in nm])
for k, (fn, lab, col) in enumerate((('new_inflow.pkl', '加わる', '#0B6E4F'), ('lost_inflow.pkl', '消える', '#B9471A'))):
    for a, r in zip(ax[2 * k:2 * k + 2].ravel(), pd.read_pickle(f'{P}/{fn}').sample(10, random_state=1).sort_values('start').itertuples()):
        H = pd.date_range(r.start, r.end, freq='h')
        for i in sorted(range(len(H)), key=lambda i: abs(i - len(H) // 2)):
            t = H[i]; g = lambda k: np.array([A[n][k].get(t, np.nan) for n in nm], float); T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); V, U = np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd)); G = K.interp(xy, T, mask); L = FL.lines(G, K.interp(xy, V, mask), K.interp(xy, U, mask), th)
            if L: break
        a.pcolormesh(lon, lat, G, cmap='RdYlBu_r', shading='nearest', alpha=.8); a.quiver(lo, la, U, V, scale=70, width=.006); a.plot([S['銚子'][1], S['館山'][1]], [S['銚子'][0], S['館山'][0]], '^', color='#111', ms=9, mec='w')
        for l in L: a.plot(l['xy'][:, 0] / K.KX + 140, l['xy'][:, 1] / K.KY + 36, 'k', lw=3.5)
        a.set_xlim(139, 141); a.set_ylim(34.8, 36.9); a.set_aspect(1.235); a.set_xticks([]); a.set_yticks([]); a.set_title(f'{lab}: {t:%Y-%m-%d %H}時\n{np.nanmin(T):.0f}〜{np.nanmax(T):.0f} ℃', fontsize=15, color=col)
fig.text(.5, .006, '太線 = 前線形成関数で引いた線、色 = 気温(図ごとに最低〜最高)、矢印 = 風、▲ = 銚子と館山', ha='center', fontsize=15); plt.tight_layout(rect=(0, .02, 1, 1)); fig.savefig(sys.argv[5], dpi=80)
