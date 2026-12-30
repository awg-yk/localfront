"""F ≥ 1 の領域への線の引き方の比べの図(2026-12-30、案。採用していない)。黒 = 今の線(等温線を選び、±10 kmで重心へ寄せる)、赤 = 案(気温が、まわり20 kmの F 重み付き平均の気温と同じ所)。紫 = F ≥ 1、茶 = 等温線(1 ℃ごと、10 kmでならした気温)。
時刻: スライドの例2つ + 確認済みの事例を番号順に等間隔で4つ(期間の真ん中の時刻)。使い方: python3 explain_region_mean.py <hourly.pkl> <地点.csv> <data> <出力.png>"""
import sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.family': 'IPAGothic', 'font.size': 15})
import kanto_grid as K, kanto_front_line as FL, kanto_region_line_test as RT, kanto_region_mean_test as RM, kanto_weighted_line_test as WL
RT.setup(*sys.argv[1:4]); H = RT.H; X = pd.read_csv(f'{sys.argv[3]}/event_exclusions.csv', parse_dates=['start', 'end']); X = X[X.excluded.isna() & X.label.notna()]; TS = [(None, pd.Timestamp('2023-12-15 21:00')), (107, pd.Timestamp('2015-12-10 21:00'))]
for k in np.linspace(0, len(X) - 1, 4).round().astype(int): e = X.iloc[k]; TS.append((e.event, e.start + (e.end - e.start) // 2)); TS[-1] = (TS[-1][0], TS[-1][1].floor('h'))
fig, ax = plt.subplots(2, 3, figsize=(18.6, 14.6))
for a, (no, t) in zip(ax.ravel(), TS):
    i = H.get_loc(t); F, p, W = RM.fields(i); a.pcolormesh(K.GX, K.GY, np.ma.masked_less(np.ma.masked_invalid(p['H']), FL.FMIN), cmap='Purples', vmin=-3, vmax=16); c = a.contour(K.GX, K.GY, p['T'], np.arange(-10, 30), colors='#a34700', linewidths=.9); a.clabel(c, fmt='%d', fontsize=11); u, v = RT.C['U'][i], RT.C['V'][i]; a.barbs(*RT.C['xy'].T, u * 2, v * 2, length=6, linewidth=1, color='#222', zorder=5)
    L = FL.lines(*F, 0, pick=RT.PK[t]) if t in RT.PK else []; Q = RM.cand(i, p, WL.center(p['T'], W, (20,)))
    for q, co, w in ((L[0]['xy'] if L else None, 'k', 5), (Q[0][1] if Q else None, '#d0021b', 3)):
        if q is not None: a.plot(*q.T, color='w', lw=w + 2.5, zorder=6); a.plot(*q.T, color=co, lw=w, zorder=7)
    no = no or X.event[(X.start <= t) & (X.end >= t)].tolist() or ''; print(no, t, '今', bool(L), '案', len(Q)); a.set_title(f"{t:%Y年%-m月%-d日%-H時}" + ('' if Q else '(赤は引けない)')); a.set(xlim=(-88, 85), ylim=(-105, 75), aspect='equal', xticks=[], yticks=[])
fig.suptitle('黒 = 今の線、赤 = まわり20 kmの平均気温の線(案)、紫 = 前線形成関数が1以上、茶 = 等温線', fontsize=21); fig.tight_layout(rect=(0, 0, 1, .98)); fig.savefig(sys.argv[4], dpi=80, facecolor='white')
