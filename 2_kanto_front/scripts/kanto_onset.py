"""止まっていた前線が急に動き出す前に、何が変わっているかを調べる(明瞭な前線145事例、16冬、時別値)。

【速さ】 kanto_speed.py の1時間ごとの速さ(前線に直角、冷たい側へ進むと正 = 暖かい空気が押し込む)。前線全体の点の中央値。
【動き出し】 直前3時間の速さがどれも |v| < 3 km/h(止まっている)で、その次の1時間に |v| >= 5 km/h になった時刻。
        正なら「暖かい空気が押し込む向きに動き出した(前進)」、負なら「冷たい空気が押し返す向きに動き出した(後退)」。
【比べる相手】 直前3時間が同じく止まっていて、その次の1時間も |v| < 3 km/h のまま止まっていた時刻(止まったまま)。
【時刻の並べ方】 動き出した1時間の終わりの正時を0時間とし、−1時間は動き出す直前の正時。
【調べる量】
  - kanto_speed.py の量: 前線の両側の気温差 dT(暖かい側 − 冷たい側、15 km)、暖かい側・冷たい側の南風成分 Vw・Vc、
    大島の南風成分、前線の平均緯度、温度傾度
  - 時別値から: 内陸の平均気温(北緯36°以北の地点)、南岸の平均気温(北緯35.3°以南の地点: 三浦・館山・勝浦・鴨川など)、
    その差(南岸 − 内陸)
  - 時刻(日本時間)
出力: <data>/onset_composite.csv、onset_summary.md、<figures>/onset_composite.png
使い方: python3 kanto_onset.py <hourly.pkl> <stations.csv> <data> <figures>
"""
import sys, pickle
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from kanto_common import load_stations

STILL, NH, GO = 3.0, 3, 5.0
KS = range(-6, 3)

A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); D, Fg = sys.argv[3], sys.argv[4]
names = [n for n in S if n in A]
Tin = pd.DataFrame({n: A[n].temp for n in names if S[n][0] >= 36.0}).mean(1)
Tco = pd.DataFrame({n: A[n].temp for n in names if S[n][0] < 35.3}).mean(1)
H = pd.read_csv(f'{D}/speed_hourly.csv', parse_dates=['t'])
sp = H[H.speed.notna()][['event', 't', 'speed']]
st = H[H.state.notna()][['event', 't', 'lat', 'dT', 'Vw', 'Vc', 'G', 'Voshima']]
M = st.merge(sp, on=['event', 't'], how='outer').sort_values(['event', 't']).set_index(['event', 't'])
M['Tin'] = Tin.reindex(M.index.get_level_values('t')).values
M['Tcoast'] = Tco.reindex(M.index.get_level_values('t')).values
M['Tdiff'] = M.Tcoast - M.Tin

cases = []
for e, g in M.groupby(level='event'):
    g = g.droplevel(0); v = g.speed
    for t in v.index:
        prev = v.reindex(pd.date_range(t - pd.Timedelta(hours=NH), t - pd.Timedelta(hours=1), freq='h'))
        if prev.isna().any() or not (prev.abs() < STILL).all() or pd.isna(v[t]): continue
        kind = 'advance' if v[t] >= GO else 'retreat' if v[t] <= -GO else 'stay' if abs(v[t]) < STILL else None
        if kind: cases.append((e, t, kind))
C = pd.DataFrame(cases, columns=['event', 't', 'kind'])
VARS = ['dT', 'Vw', 'Vc', 'Voshima', 'lat', 'G', 'Tin', 'Tcoast', 'Tdiff', 'speed']
rows = []
for _, c in C.iterrows():
    for k in KS:
        t = c.t + pd.Timedelta(hours=k)
        r = M.loc[(c.event, t)] if (c.event, t) in M.index else None
        d = dict(event=c.event, t0=c.t, kind=c.kind, k=k, hour=(c.t.hour))
        for x in VARS: d[x] = (r[x] if r is not None else np.nan)
        if r is None:
            d['Tin'], d['Tcoast'] = Tin.get(t, np.nan), Tco.get(t, np.nan); d['Tdiff'] = d['Tcoast'] - d['Tin']
        rows.append(d)
R = pd.DataFrame(rows); R.to_csv(f'{D}/onset_composite.csv', index=False)

# まとめ: 直前(−1時間)の値と、−4 → −1時間の変化を比べる
LAB = dict(advance='前進(暖かい空気が押し込む)', retreat='後退(冷たい空気が押し返す)', stay='止まったまま')
L = ['# 止まっていた前線が動き出す前(明瞭な前線145事例、16冬、時別値)', '',
     f'動き出し: 直前{NH}時間の速さがどれも |v| < {STILL:g} km/h で、次の1時間に |v| >= {GO:g} km/h。'
     f'止まったまま: 同じく止まっていて、次の1時間も |v| < {STILL:g} km/h。', '']
n = C.kind.value_counts(); L += [f'- 前進 {n.get("advance", 0)} 回、後退 {n.get("retreat", 0)} 回、止まったまま {n.get("stay", 0)} 回', '']
hr = C.assign(h=C.t.dt.hour)
L += ['## 時刻(動き出した1時間の終わり、日本時間)', '', '| | 0〜5時 | 6〜11時 | 12〜17時 | 18〜23時 |', '|---|---|---|---|---|']
for kd in ('advance', 'retreat', 'stay'):
    x = hr[hr.kind == kd].h; b = np.histogram(x, bins=[0, 6, 12, 18, 24])[0]
    L.append(f'| {LAB[kd]} | ' + ' | '.join(f'{v / max(len(x), 1) * 100:.0f}%' for v in b) + ' |')
L += ['', '## 直前の値(−1時間)と、直前3時間の変化(−4 → −1時間)。中央値。止まったままとの差の検定(Mann–Whitney)の p 値', '',
      '| 量 | 前進 | 後退 | 止まったまま | p(前進) | p(後退) |', '|---|---|---|---|---|---|']
NAME = dict(dT='前線の両側の気温差 (℃)', Vw='暖かい側の南風成分 (m/s)', Vc='冷たい側の南風成分 (m/s)', Voshima='大島の南風成分 (m/s)',
            lat='前線の平均緯度 (°)', G='温度傾度 (℃/100 km)', Tin='内陸の気温 (℃)', Tcoast='南岸の気温 (℃)', Tdiff='南岸 − 内陸 (℃)')
W = R.pivot_table(index=['event', 't0', 'kind'], columns='k', values=list(NAME) + ['speed'], dropna=False).reset_index()
for x in NAME:
    for lab, f in (('', lambda w: w[(x, -1)]), ('の変化', lambda w: w[(x, -1)] - w[(x, -4)])):
        v = {kd: f(W[W.kind == kd]).dropna() for kd in ('advance', 'retreat', 'stay')}
        p = {kd: (stats.mannwhitneyu(v[kd], v['stay']).pvalue if len(v[kd]) > 2 else np.nan) for kd in ('advance', 'retreat')}
        L.append(f'| {NAME[x]}{lab} | {v["advance"].median():+.2f} | {v["retreat"].median():+.2f} | {v["stay"].median():+.2f} | {p["advance"]:.3f} | {p["retreat"]:.3f} |')
open(f'{D}/onset_summary.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))

# 図: 合成(中央値)
show = [('dT', 'temperature difference across front (C)'), ('Vw', 'warm-side south wind (m/s)'), ('Vc', 'cold-side south wind (m/s)'),
        ('Tdiff', 'south coast minus inland temperature (C)'), ('Tin', 'inland temperature change from -4 h (C)'), ('lat', 'front latitude (deg)')]
col = dict(advance='#f47230', retreat='#257de0', stay='#8a8f98'); lab = dict(advance='starts to advance (warm air pushes)', retreat='starts to retreat (cold air pushes)', stay='stays')
fig, axs = plt.subplots(2, 4, figsize=(17, 7.6))
for a_, (x, tl) in zip(axs.flat, show):
    for kd in ('stay', 'retreat', 'advance'):
        z = W[W.kind == kd]
        y = np.array([z[(x, k)] - (z[(x, -4)] if x == 'Tin' else 0) for k in KS], dtype=float)
        med = np.nanmedian(y, 1); q1, q3 = np.nanpercentile(y, 25, 1), np.nanpercentile(y, 75, 1)
        a_.plot(list(KS), med, color=col[kd], lw=2, marker='o', ms=4, label=lab[kd])
        a_.fill_between(list(KS), q1, q3, color=col[kd], alpha=.12, lw=0)
    a_.axvline(-0.5, color='#666666', lw=1, ls='--'); a_.set_title(tl, fontsize=10); a_.set_xticks(list(KS))
    a_.spines[['top', 'right']].set_visible(False)
a_ = axs.flat[6]
for kd in ('stay', 'retreat', 'advance'):
    z = W[W.kind == kd]; y = np.array([z[('speed', k)] for k in KS], dtype=float)
    a_.plot(list(KS), np.nanmedian(y, 1), color=col[kd], lw=2, marker='o', ms=4)
a_.axvline(-0.5, color='#666666', lw=1, ls='--'); a_.set_title('front speed (km/h, + = toward cold side)', fontsize=10); a_.set_xticks(list(KS))
a_.spines[['top', 'right']].set_visible(False)
a_ = axs.flat[7]
for i, kd in enumerate(('advance', 'retreat', 'stay')):
    x = C[C.kind == kd].t.dt.hour; b = np.histogram(x, bins=np.arange(0, 25, 3))[0] / max(len(x), 1) * 100
    a_.bar(np.arange(0, 24, 3) + 0.6 + i * 0.9, b, width=0.85, color=col[kd])
a_.set_xticks(np.arange(0, 25, 3)); a_.set_xlabel('hour (JST) at end of first moving hour'); a_.set_title('time of day (% of cases)', fontsize=10)
a_.spines[['top', 'right']].set_visible(False)
for a_ in axs[1, :3]: a_.set_xlabel('hours from start of movement')
h_, l_ = axs.flat[0].get_legend_handles_labels()
fig.legend(h_[::-1], [f'{t} (n={n.get(k, 0)})' for t, k in zip(l_[::-1], ('advance', 'retreat', 'stay'))], loc='upper center', ncol=3, frameon=False, fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(f'{Fg}/3_speed/onset_composite.png', dpi=100)
