"""10分値の気温の変化を、前線の速さで距離に直した図(kanto_time_gradient.py の結果。5 km/h 以上で動いた通過だけ)。左 = 1つの例、右 = 重ね合わせ。速さの見積もりへの敏感さと、事例ごとの抜き取り(bootstrap)の幅も出す。
使い方: python3 kanto_time_gradient_fig.py <10分値.pkl> <kanto_time_gradient の出力.csv> <事例番号> <地点> <出力.png>"""
import sys, pickle
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
A = pickle.load(open(sys.argv[1], 'rb')); P = pd.read_csv(sys.argv[2], parse_dates=['t']); H, M = pd.Timedelta('1h'), pd.Timedelta('10min'); Q = P[P.c.abs() >= 5].reset_index(drop=True); X = np.arange(-12, 12.1, 1); ev, st, O = int(sys.argv[3]), sys.argv[4], sys.argv[5]


def prof(r, x=X):
    """前線からの距離 x(暖かい側が正)での気温。距離 = 速さ × 通過からの時間。通過の時刻の気温からの差。前後1時間より外は使わない"""
    T = A[r.st].temp.reindex(pd.date_range(r.t - H, r.t + H, freq=M)); d = np.arange(-6, 7) / 6 * r.c; v = T.values - T.values[6]; i = np.argsort(d); return np.interp(x, d[i], v[i], left=np.nan, right=np.nan)


Z = np.array([prof(r) for r in Q.itertuples()]); n = np.isfinite(Z).sum(0); k = n >= 30; lo, md, hi = np.nanpercentile(Z, [25, 50, 75], axis=0)
R = np.random.default_rng(0); g = {e: q for e, q in Q.groupby('event')}; B = np.array([pd.concat([g[e] for e in R.choice(list(g), len(g))])[['g10', 'g5']].median().values for _ in range(1000)]); print('95%の幅(事例で抜き取り) g10, g5', np.percentile(B, [2.5, 97.5], axis=0).round(1).tolist(), '通過', len(Q), '事例', len(g)); print('月', Q.t.dt.month.value_counts().sort_index().to_dict(), '時刻(18〜6時)', round(((Q.t.dt.hour >= 18) | (Q.t.dt.hour < 6)).mean(), 2))
print('速さが本当は1.5倍だったら(同じ気温差を1.5倍の距離で割る)', (Q[['g10', 'g5']].median() / 1.5).round(1).to_dict()); print('事例ごとの中央値', Q.groupby('event')[['g10', 'g5']].median().median().round(1).to_dict(), ' g5が5以上', round((Q.g5 >= 5).mean(), 2), '相手', round((Q.c5 >= 5).mean(), 2))
plt.rcParams.update({'font.family': 'IPAGothic', 'font.size': 15}); fig, ax = plt.subplots(1, 2, figsize=(15, 6.4), gridspec_kw=dict(left=.06, right=.985, top=.91, bottom=.13, wspace=.2)); RD, BL, GY = '#C1121F', '#2A6FB0', '#5B6470'
r = next(q for q in Q[(Q.event == ev) & (Q.st == st)].itertuples()); T = A[st].temp[r.t - 2 * H:r.t + 2 * H]; h = T[T.index.minute == 0]; a = ax[0]; hr = lambda i: (i - r.t.normalize()) / H
a.plot(hr(T.index), T.values, '-o', color=RD, ms=5, lw=2, label='10分ごと'); a.plot(hr(h.index), h.values, 'o', ms=13, mfc='none', mec=BL, mew=2.4, label='1時間ごと'); a.axvline(hr(r.t), color=GY, lw=1.5, ls='--'); a.text(hr(r.t) + .05, a.get_ylim()[1], '前線が通過', va='top', color=GY); a.set_xlabel(f'{r.t:%Y年%-m月%-d日} の時刻'); a.set_ylabel('気温 (℃)'); a.set_xticks(np.arange(np.ceil(hr(T.index[0])), hr(T.index[-1]) + .01)); a.set_xticklabels([f'{int(x) % 24}時' for x in a.get_xticks()]); a.legend(frameon=False, loc='lower right'); a.set_title(f'例: No.{ev}、{st}(前線の速さ {abs(r.c):.0f} km/h)', loc='left', fontsize=17, color='#14213D', pad=12)
a = ax[1]; a.fill_between(X[k], lo[k], hi[k], color=RD, alpha=.16, lw=0, label='真ん中の半分'); a.plot(X[k], md[k], '-o', color=RD, lw=2.4, ms=5, label='中央値(10分値)'); a.plot([-5, 5], [-2.5, 2.5], color=GY, lw=1.8, ls='--', label='定義の下限 5℃/10 km'); a.axvline(0, color='#AAB', lw=1); a.axhline(0, color='#AAB', lw=1); a.set_xlabel('前線からの距離 (km)   ← 寒気側   暖気側 →'); a.set_ylabel('通過したときの気温からの差 (℃)'); a.legend(frameon=False, loc='upper left'); a.set_title(f'重ね合わせ: {len(Q)}回の通過({len(g)}事例)', loc='left', fontsize=17, color='#14213D', pad=12)
[x.spines[s].set_visible(False) for x in ax for s in ('top', 'right')]; [x.grid(axis='y', color='#E6E8EC') for x in ax]; fig.savefig(O, dpi=95, facecolor='white'); print(dict(zip(X[k], md[k].round(2))), n.tolist())
