"""関東の気象台等(ダウンロードツール取得の10分値)を使った事例解析のテスト: 2023年12月15日。

先行研究(序論)が取り上げた局地前線の事例。冬の夜、南西の暖気が南の海側から入り、内陸の冷気との間に
前線ができる。この日の「通過時刻」を地点ごとに求め、(1)通過した地点・しなかった地点、(2)通過時刻の
差から求めた移動速度、を試す。通過の判定方法を決めるための試作であり、確定した方法ではない。

使い方: python3 kanto_case.py <データZIP> [<PNG出力先>]
    例:  python3 kanto_case.py ../data/kanto_気象台10分値_2023-12テスト.zip ../out/figures
出力: <PNG出力先>/kanto_case_20231215.png

--- 通過時刻の定義(試作) ---
    各時刻 t について「t の後30分(t+10〜t+30分) の気温」と「t の前30分(t-30〜t-10分)」の平均の差ではなく、
    単純に 気温(t+30分) - 気温(t-30分) を取り、12:00〜翌0:00 の最大になる t を通過時刻とする。
    上昇量が小さい(2℃未満)地点は「通過していない」とみなす。
--- 速度の出し方(試作) ---
    通過時刻が分かった3地点以上で、 t = t0 + s・x  (x=地点の位置[km], s=スローネス[h/km]) を最小二乗で当てはめ、
    移動方向 = s の向き、速さ = 1/|s| とする(平面波の当てはめ)。3地点ちょうどなら誤差の見積もりはできない。
"""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from kanto_load import load_zip

ZIP = sys.argv[1]
FIG = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'out', 'figures')

# 地点名(英語表記は図用・日本語フォントが無いため), 緯度, 経度
ST = {'横浜': ('Yokohama', 35.44, 139.65), '千葉': ('Chiba', 35.60, 140.10), '東京': ('Tokyo', 35.69, 139.75),
      '銚子': ('Choshi', 35.74, 140.86), 'つくば': ('Tsukuba', 36.06, 140.13), '熊谷': ('Kumagaya', 36.15, 139.38),
      '水戸': ('Mito', 36.38, 140.47), '前橋': ('Maebashi', 36.41, 139.06), '宇都宮': ('Utsunomiya', 36.55, 139.87),
      '館山': ('Tateyama', 34.99, 139.87), '勝浦': ('Katsuura', 35.15, 140.31)}
T0, T1 = pd.Timestamp('2023-12-15 12:00'), pd.Timestamp('2023-12-16 00:00')
A = load_zip(ZIP)

# --- 通過時刻 ---
res = {}
for n in ST:
    d = A[n].loc[T0:T1]
    dT = d.temp.shift(-3) - d.temp.shift(3)          # t の30分後の気温 - 30分前の気温
    res[n] = (dT.idxmax(), float(dT.max()))
print('地点 通過時刻 上昇量(30分前→30分後)')
for n, (t, v) in res.items():
    print(f'  {n:<4} {t:%H:%M}  {v:+.1f} ℃  {"通過" if v >= 2.0 else "(上昇小: 未通過とみなす)"}')

# --- 平面波の当てはめ(通過した地点のうち、南から入る3地点) ---
use = ['横浜', '千葉', '東京']
lat0, lon0 = ST['東京'][1], ST['東京'][2]
X = np.array([[(ST[n][2] - lon0) * 111.32 * math.cos(math.radians(lat0)), (ST[n][1] - lat0) * 110.57] for n in use])
tt = np.array([(res[n][0] - res['東京'][0]).total_seconds() / 3600 for n in use])       # 東京の通過を0とした時間[h]
M = np.c_[X, np.ones(len(use))]
sol, *_ = np.linalg.lstsq(M, tt, rcond=None)         # tt = sx*x + sy*y + t0
sx, sy = sol[0], sol[1]
V = 1 / math.hypot(sx, sy)                           # 速さ [km/h]
brg = math.degrees(math.atan2(sx, sy)) % 360         # 進む向き(北0°, 時計回り)
print(f'\n平面波の当てはめ({"・".join(use)}): 前線は方位 {brg:.0f}° の向きへ {V:.1f} km/h')
for n, x, t in zip(use, X, tt): print(f'  {n}: 位置(東,北)=({x[0]:.1f},{x[1]:.1f}) km  東京からの時刻差 {t:+.1f} h')

# --- 図 ---
show = ['横浜', '千葉', '東京', 'つくば', '熊谷', '水戸']
col = dict(zip(show, ['#d95f02', '#1b9e77', '#7570b3', '#e7298a', '#66a61e', '#666666']))
fig, ax = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
for n in show:
    d = A[n].loc[T0:T1]
    en = ST[n][0]
    ax[0].plot(d.index, d.temp, color=col[n], label=en, lw=1.6)
    ax[1].scatter(d.index, d.wd, s=6, color=col[n])
    ax[2].plot(d.index, d.ws, color=col[n], lw=1.2)
    if res[n][1] >= 2.0:
        for a in ax: a.axvline(res[n][0], color=col[n], ls=':', lw=1)
ax[0].set_ylabel('temperature (C)'); ax[0].legend(ncol=6, fontsize=8, loc='upper left')
ax[1].set_ylabel('wind direction (deg, from)'); ax[1].set_yticks([0, 90, 180, 270, 360])
ax[1].axhspan(180, 270, color='orange', alpha=0.08)
ax[2].set_ylabel('wind speed (m/s)')
ax[2].set_xlabel('JST, 2023-12-15 (dotted = passage time where temp rise >= 2 C)')
ax[0].set_title(f'2023-12-15 case: warm SW flow from the coast. Plane-wave fit (Yokohama, Chiba, Tokyo): '
                f'{V:.1f} km/h toward {brg:.0f} deg', fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'kanto_case_20231215.png'), dpi=90)
