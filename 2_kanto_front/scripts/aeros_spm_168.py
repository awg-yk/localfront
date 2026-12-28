"""No.168(300事例のときの番号。今は No.169。番号の対応は data/event_number_map_310.csv。2018年3月8〜9日)で SPM が寒気側より暖気側で高い理由を調べた図(試し、2026-12-26、ユーザーの疑問)。検出の条件には使わない。
(a) 急に暖まった局(2時間で4 ℃以上)を、一番暖まった時刻でそろえた SPM の中央値と上位25%の境、PM2.5 の中央値 (b) 銚子栄(ずっと暖気側)の SPM と風速 (c) 300事例: 寒気側と暖気側の SPM
使い方: python3 -W ignore aeros_spm_168.py <時間値 pkl(2017年度の3月分、SPM・PM25・TEMP・HUM・WS)> <線の両側の平均 pkl> <出力.png> <アメダス hourly.pkl>"""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D = pd.read_pickle(sys.argv[1]).astype(float).loc[(slice(None), slice('2018-03-08 06:00', '2018-03-09 12:00')), :]; T = D.TEMP.unstack(0); R = []
for s in T:
    if T[s].diff(2).max() >= 4:
        t0 = T[s].diff().idxmax(); q = D.xs(s); R += [(h, *q.loc[t, ['SPM', 'PM25', 'HUM']]) for h in range(-5, 9) for t in [t0 + pd.Timedelta(hours=h)] if t in q.index]
g = pd.DataFrame(R, columns=['h', 'S', 'P', 'H']).groupby('h'); C = D.xs('12202090'); E = pd.read_pickle(sys.argv[2]).groupby('id')[['SPM暖', 'SPM寒']].median().dropna()
plt.rcParams.update({'font.family': 'IPAGothic', 'font.size': 16}); INK = '#14213D'; fig, ax = plt.subplots(1, 3, figsize=(23, 7.2), gridspec_kw=dict(wspace=.2, left=.04, right=.99, top=.89, bottom=.12))
a = ax[0]; a.plot(g.S.quantile(.75), color='#D9905F', lw=3, ls='--', marker='o', label='SPM(上位25%の境)'); a.plot(g.S.median(), color='#B9471A', lw=4.5, marker='o', label='SPM(中央値)'); a.plot(g.P.median(), color='#2F5D8A', lw=4, marker='o', label='PM2.5(中央値)'); a.axvline(0, color='black', lw=2); a.set_title('① 暖気が届いた瞬間だけ跳ね上がる(128局)', color=INK, fontsize=20); a.set_xlabel('暖気が届いてからの時間 [時間]'); a.set_ylabel('濃さ [μg/m³]'); a.legend(fontsize=15); a.set_ylim(0, 60)
a = ax[1]; h = (C.index - pd.Timestamp('2018-03-08')) / pd.Timedelta('1h'); a.plot(h, C.SPM, color='#B9471A', lw=4.5, marker='o'); a.set_title('② 海岸では南風が強まるほど高い(銚子)', color=INK, fontsize=20); a.set_ylabel('SPM [μg/m³]'); a.set_xticks(range(6, 37, 6)); a.set_xticklabels(['8日6時', '12時', '18時', '9日0時', '6時', '12時']); a.set_ylim(0, 125)
w = pd.read_pickle(sys.argv[4])['銚子'].ws.reindex(C.index)
for x, v in list(zip(h, w))[::3]: a.text(x, 4, f'{v:.0f}', ha='center', color='#2F5D8A', fontsize=17)
a.text(h[0], 11, '銚子(気象台)の風速 [m/s]', color='#2F5D8A', fontsize=16)
a = ax[2]; m = E['SPM暖'] > E['SPM寒']; a.scatter(E['SPM寒'][~m], E['SPM暖'][~m], s=45, color='#9FB3C8', edgecolor='#5C6B7A', lw=.5, label=f'寒気側が高い({(~m).sum()}事例)'); a.scatter(E['SPM寒'][m], E['SPM暖'][m], s=45, color='#E0A27A', edgecolor='#8A4A22', lw=.5, label=f'暖気側が高い({m.sum()}事例)'); a.plot([0, 80], [0, 80], color='black', lw=1.5); a.scatter(*E.loc[168, ['SPM寒', 'SPM暖']], s=260, color='#B9471A', edgecolor='black', zorder=5); a.annotate('No.168', E.loc[168, ['SPM寒', 'SPM暖']], xytext=(14, 47), fontsize=19, arrowprops=dict(arrowstyle='-', color='black')); a.set_xlim(0, 80); a.set_ylim(0, 72); a.set_xlabel('寒気側の SPM [μg/m³]'); a.set_ylabel('暖気側の SPM [μg/m³]'); a.set_title('③ 逆になるのは寒気側がきれいな事例', color=INK, fontsize=20); a.legend(fontsize=15, loc='upper right')
for a in ax: a.grid(alpha=.3)
fig.savefig(sys.argv[3], dpi=75, facecolor='white'); print(E.loc[168].to_dict(), (E['SPM寒'] <= 10).sum(), m[E['SPM寒'] <= 10].mean().round(2), m[E['SPM寒'] > 20].mean().round(2), (E['SPM寒'] > 20).sum())
