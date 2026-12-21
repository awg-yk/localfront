"""前線の西側と東側で動き方が違う場面を数える(明瞭な前線145事例、16冬、時別値)。

【前線の位置】 kanto_speed.py と同じ(上位3%の前線ラインを延ばした線、2 kmおきの点、点ごとの「暖かい側」の向き)。
【点ごとの動き】 時刻 t の線の各点から、3時間前の線の最も近い点を探し(60 km以内)、前線に直角な向きの移動を3で割る(km/h)。
        冷たい側へ進む(暖かい空気が押し込む = 前進)を正、暖かい側へ戻る(冷たい空気が押し返す = 後退)を負とする。
        3時間にするのは、1時間では位置のぶれ(1〜2 km)が大きいため(場所ごとの速度の地図と同じ区切り)。
【西側と東側】 時刻 t の線の、対応がとれた点を、経度の中央で西半分と東半分に分ける。どちらも10点(約20 km)以上あるときだけ使う。
        それぞれの半分の点の速さの中央値で、前進(+2 km/h 以上)・後退(−2 km/h 以下)・停滞(それ以外)に分ける。
【数え方】 1時間ごと(3時間の区切りを1時間ずつずらす)の「時間」と、その組み合わせが1回でもあった「事例」の両方で数える。
出力: <data>/ew_motion_hourly.csv、ew_motion_summary.md、<figures>/ew_motion.png
使い方: python3 kanto_ew_motion.py <hourly.pkl> <stations.csv> <data> <figures>
"""
import sys, pickle
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import kanto_grid as K
import kanto_speed as KS
from kanto_common import load_stations

W_H, DMAX, NMIN, STOP = 3, 60.0, 10, 2.0
A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); D, Fg = sys.argv[3], sys.argv[4]
names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
KS.A, KS.names, KS.xy, KS.mask, KS.THR = A, names, xy, mask, float(np.load(f'{D}/nm_runs.npz')['thrs'][KS.K_THR])
E = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end'])


def point_speeds(a, b):
    ok = np.isfinite(a['n']).all(1)
    if ok.sum() < NMIN: return None
    d, j = cKDTree(a['P'][ok]).query(b['P'], distance_upper_bound=DMAX); m = np.isfinite(d)
    if m.sum() < 2 * NMIN: return None
    disp = b['P'][m] - a['P'][ok][j[m]]
    return b['P'][m, 0], -(disp * a['n'][ok][j[m]]).sum(1) / W_H


cls = lambda v: 'advance' if v >= STOP else 'retreat' if v <= -STOP else 'stall'
rows = []
for _, r in E.iterrows():
    hrs = pd.date_range(r.start, r.end, freq='h'); st = {t: KS.hour_state(t) for t in hrs}
    for t in hrs[W_H:]:
        a, b = st.get(t - pd.Timedelta(hours=W_H)), st[t]
        if not (a and b): continue
        ps = point_speeds(a, b)
        if ps is None: continue
        x, v = ps; xm = np.median(x); w_, e_ = v[x < xm], v[x >= xm]
        if len(w_) < NMIN or len(e_) < NMIN: continue
        vw, ve = float(np.median(w_)), float(np.median(e_))
        rows.append(dict(event=r.event, t=t, v_west=vw, v_east=ve, v_all=float(np.median(v)), split_lon=140 + xm / K.KX,
                         west=cls(vw), east=cls(ve), whole=cls(float(np.median(v)))))
    if r.event % 20 == 0: print(r.event, flush=True)
R = pd.DataFrame(rows); R.to_csv(f'{D}/ew_motion_hourly.csv', index=False)

JP = dict(advance='前進', retreat='後退', stall='停滞')
order = [('advance', 'advance'), ('retreat', 'retreat'), ('stall', 'stall'),
         ('stall', 'advance'), ('advance', 'stall'), ('stall', 'retreat'), ('retreat', 'stall'),
         ('retreat', 'advance'), ('advance', 'retreat')]
L = ['# 前線の西側と東側の動き方(明瞭な前線145事例、16冬、時別値、3時間の区切り)', '',
     f'使えた時間 {len(R)}(事例 {R.event.nunique()})。西と東の分け目の経度の中央値 {R.split_lon.median():.2f}°E(25〜75%: '
     f'{R.split_lon.quantile(.25):.2f}〜{R.split_lon.quantile(.75):.2f}°E)。', '',
     '| 西側 | 東側 | 時間 | 割合 | その組み合わせがあった事例 | 前線全体(中央値)での判定 |', '|---|---|---|---|---|---|']
for w_, e_ in order:
    x = R[(R.west == w_) & (R.east == e_)]
    wh = x.whole.value_counts(); whs = '、'.join(f'{JP[k]}{wh.get(k, 0)}' for k in ('advance', 'stall', 'retreat') if wh.get(k, 0))
    L.append(f'| {JP[w_]} | {JP[e_]} | {len(x)} | {len(x) / len(R) * 100:.0f}% | {x.event.nunique()} | {whs} |')
same = (R.west == R.east).mean() * 100; opp = R[((R.west == 'retreat') & (R.east == 'advance')) | ((R.west == 'advance') & (R.east == 'retreat'))]
L += ['', f'- 西と東が同じ動き {same:.0f}%、片方だけ動く {((R.west != R.east) & ~R.index.isin(opp.index)).mean() * 100:.0f}%、'
      f'逆向き(片方が前進、もう片方が後退) {len(opp) / len(R) * 100:.0f}%({opp.event.nunique()} 事例)。']
o2 = R[(R.west == 'retreat') & (R.east == 'advance')]
if len(o2):
    L += ['', '## 西側が後退(冷たい空気が押し返す)、東側が前進(暖かい空気が押し込む)の時間(日本時間)', '']
    for e, g in o2.groupby('event'):
        L.append(f'- 事例{e}: ' + '、'.join(f'{t:%Y-%m-%d %H時}(西 {a:+.1f}、東 {b:+.1f} km/h)' for t, a, b in zip(g.t, g.v_west, g.v_east)))
o3 = R[(R.west == 'advance') & (R.east == 'retreat')]
if len(o3):
    L += ['', '## 西側が前進、東側が後退の時間(日本時間)', '']
    for e, g in o3.groupby('event'):
        L.append(f'- 事例{e}: ' + '、'.join(f'{t:%Y-%m-%d %H時}(西 {a:+.1f}、東 {b:+.1f} km/h)' for t, a, b in zip(g.t, g.v_west, g.v_east)))
open(f'{D}/ew_motion_summary.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))

# 図: 西側の速さ(横)と東側の速さ(縦)の散布図。±2 km/h の線で9つに分ける
fig, ax = plt.subplots(figsize=(6.6, 6.2))
ax.scatter(R.v_west.clip(-15, 15), R.v_east.clip(-15, 15), s=9, color='#257de0', alpha=.45, edgecolor='none')
for v in (-STOP, STOP): ax.axvline(v, color='#666666', lw=1, ls='--'); ax.axhline(v, color='#666666', lw=1, ls='--')
ax.plot([-15, 15], [-15, 15], color='#c9cdd3', lw=1)
for (w_, e_), (xx, yy) in {('retreat', 'advance'): (-9, 12), ('advance', 'retreat'): (9, -12), ('stall', 'stall'): (0, 0),
                           ('advance', 'advance'): (9, 12), ('retreat', 'retreat'): (-9, -12)}.items():
    n = ((R.west == w_) & (R.east == e_)).sum()
    ax.text(xx, yy, f'{n / len(R) * 100:.0f}%', ha='center', va='center', fontsize=11, color='#191919',
            bbox=dict(facecolor='white', edgecolor='none', alpha=.8, pad=1))
ax.set_xlim(-15, 15); ax.set_ylim(-15, 15)
ax.set_xlabel('west half speed (km/h)   - : cold air pushes back | + : warm air pushes in')
ax.set_ylabel('east half speed (km/h)')
ax.set_title(f'Movement of the west and east halves of the front\n(3-hour windows, n={len(R)} hours, 145 clear events)', fontsize=10)
ax.spines[['top', 'right']].set_visible(False); fig.tight_layout(); fig.savefig(f'{Fg}/3_speed/ew_motion.png', dpi=110)
