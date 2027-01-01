"""熊谷の上空の風を、冬型らしい事例とほかの事例で比べる図(2027-01-01、ユーザーの質問: 冬型のときは Seino ほか (2003) の図16 の構造と違うのではないか)。
事例ごとに、期間の平均の風を高さごとに求め、南風成分が1 m/s以上 / 1 m/s未満 / 北風成分が1 m/s以上 の事例の割合を積み上げ棒で示す。右の矢印は成分ごとの中央値の風(上が北)。
冬型らしい = 期間の半分以上で、1〜2.5 km 平均の風が西〜北北西10 m/s以上(winter_events.csv)。
使い方: python3 explain_winter_profile.py <data> <viewer> <out.png>"""
import sys, json
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D, V, OUT = sys.argv[1:4]; R = pd.read_csv(f'{D}/winter_events.csv').set_index('event'); G = {True: [], False: []}; o = []
for i in R.index[R.hours > 0]:
    e = json.load(open(f'{V}/ev_{i}.json')); p = e['prof'] and e['prof'].get('熊谷')
    if not p: continue
    f = [a['in'] for a in e['frames']]; u, v = [np.array([[np.nan if x is None else x / 10 for x in r] for r in p[k]], float)[f][:, :7] for k in ('u', 'v')]
    n = np.isfinite(v).sum(0) >= 3; m = np.array([np.where(n, np.nanmean(np.where(np.isfinite(a), a, np.nan), 0), np.nan) for a in (u, v)]); w = bool(R.winter[i] >= .5); G[w].append(m); o.append((i, w, np.nanmean(m[1][2:5]), R.confirmed[i], R.new18[i]))
H = e['ph'][:7]; plt.rcParams.update({'font.family': 'IPAPGothic', 'font.size': 14}); f, ax = plt.subplots(1, 2, figsize=(14, 6.6), sharey=True, constrained_layout=True)
for a, w, t in ((ax[0], False, 'ほかの事例'), (ax[1], True, '冬型らしい事例')):
    Q = np.array(G[w])
    for j, h in enumerate(H):
        v = Q[:, 1, j]; v = v[np.isfinite(v)]; s = [(v <= -1).mean(), ((v > -1) & (v < 1)).mean(), (v >= 1).mean()]; x = 0
        for q, c, k in zip(s, ('#2a78d6', '#d9d8d2', '#e34948'), ('#fff', '#333', '#fff')):
            a.barh(j, q * 100, left=x, height=.78, color=c, edgecolor='#fff', linewidth=2)
            if q > .07: a.text(x + q * 50, j, f'{q * 100:.0f}', ha='center', va='center', color=k)
            x += q * 100
        U, W = np.nanmedian(Q[:, 0, j]), np.nanmedian(Q[:, 1, j]); S = np.hypot(U, W); a.annotate('', xy=(112 + 6 * U / S, j + .42 * W / S), xytext=(112 - 6 * U / S, j - .42 * W / S), arrowprops=dict(arrowstyle='-|>', lw=2, color='#111')); a.text(121, j, f'{S:.0f} m/s', va='center', fontsize=12); print(t, h, len(v), np.round(s, 2), round(U, 1), round(W, 1))
    a.set(xlim=(0, 135), xticks=[0, 50, 100], xlabel='事例の割合(%)', yticks=range(7), yticklabels=[f'{h} m' for h in H], title=f'{t}({len(Q)})'); [a.spines[k].set_visible(False) for k in ('top', 'right', 'left')]; a.tick_params(length=0)
f.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in ('#2a78d6', '#d9d8d2', '#e34948')], ['北風成分 1 m/s以上', 'どちらも 1 m/s未満', '南風成分 1 m/s以上'], loc='outside lower center', ncol=3, frameon=False); f.suptitle('熊谷の上空の風(事例の期間の平均)。矢印 = 真ん中の値の風、上が北'); plt.savefig(OUT, dpi=110)
O = pd.DataFrame(o, columns=['event', 'winter', 'v_aloft', 'confirmed', 'new18']); O['south'] = O.v_aloft >= 1; print(pd.crosstab(O.winter, O.south, margins=True)); print('確認済み', pd.crosstab(O.winter[O.confirmed], O.south[O.confirmed])); q = O[O.winter & ~O.south]; print('冬型で上空に南風なし', len(q), q.event.tolist(), '確認済み', q[q.confirmed].event.tolist(), '加わった18', q[q.new18].event.tolist())
