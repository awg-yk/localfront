"""線をはさむ隣どうしの2地点のうち、気温差が5 ℃以上の組だけを取り出した2つの図(2026-12-29、ユーザーの希望)。今の局地前線の事例の期間中、線がある全時刻。
  1. <出力フォルダ>/pair5_gradient.png: 線と交わる所の温度傾度(ならす前)の分布
  2. <出力フォルダ>/pair5_where.png: どの2地点の組で多いか(地図と、上位15組)
点の表 = explain_f_vs_dt.py <hourly.pkl> <地点.csv> ../data - <点の表.csv.gz> 1 の出力。気温差は 10 km より近い組だけ ℃/10 km
使い方: python3 explain_pair5.py <点の表.csv.gz> <地点.csv> <viewer> <標高タイル> <出力フォルダ>"""
import sys, csv
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.collections import LineCollection
from kanto_common import load_stations
from kanto_dem import load_dem
import kanto_grid as K, kanto_strong_lines as SL
TAB, SPT, VW, DEM, OUT = sys.argv[1:6]; plt.rcParams.update({'font.family': 'IPAPGothic', 'font.size': 14, 'axes.edgecolor': '#b5b5b5', 'xtick.color': '#555', 'ytick.color': '#555', 'axes.spines.top': False, 'axes.spines.right': False})
Z = pd.read_csv(TAB, parse_dates=['t']); ok = Z.dT >= 5 - 1e-3; H = Z.t.nunique(); G = Z.grad0[ok].dropna(); L = Z.grad0[~ok].dropna(); THR = 13.0
print('時刻', H, '組', len(Z), '5 ℃以上', ok.sum(), '温度傾度 5・10・25・50・75・90%', np.percentile(G, [5, 10, 25, 50, 75, 90]).round(1), '13以上', (G >= THR).mean().round(3), '5 ℃未満の組: 中央値', L.median().round(1), '13以上', (L >= THR).mean().round(3), {x: round((G >= x).mean(), 3) for x in (15, 20, 25, 30, 50)})
# 1
fig, a = plt.subplots(figsize=(11.5, 6.8)); fig.subplots_adjust(left=.085, right=.975, top=.81, bottom=.115); b = np.arange(0, 72, 2)
a.hist(G, b, color='#257de0', edgecolor='white', lw=1, label=f'5 ℃以上の組({len(G):,})'); a.hist(L, b, histtype='step', color='#8a8a8a', lw=1.8, label=f'5 ℃未満の組({len(L):,}、比べる用)'); T = a.get_ylim()[1]
a.axvline(THR, color='#d1480b', lw=2); a.text(THR - .5, T * .97, '上位20%\n(13.0)', ha='right', va='top', fontsize=13); m = G.median(); a.axvline(m, color='#191919', lw=1.8, ls=(0, (5, 3))); a.text(m + .5, T * .97, f'5 ℃以上の組の\n中央値 {m:.1f}', va='top', fontsize=13)
a.set_xlim(0, 60); a.set_xlabel('線と交わる所の温度傾度(ならす前の格子の値、℃/100 km)'); a.set_ylabel('組の数(1時刻の1組を1と数える)'); a.legend(frameon=False, loc='upper right', bbox_to_anchor=(1, .82), fontsize=13); a.grid(axis='y', color='#ececec', lw=.8); a.set_axisbelow(True)
fig.text(.03, .935, f'5 ℃以上の組の{(G >= THR).mean() * 100:.0f}%は、温度傾度が上位20%(13.0 ℃/100 km)以上の所にある', fontsize=19, color='#191919'); fig.text(.03, .885, f'今の268事例の期間中、線がある{H:,}時刻。線をはさむ、隣どうしの2地点', fontsize=13, color='#555'); fig.savefig(f'{OUT}/pair5_gradient.png', dpi=130, facecolor='white')
# 2
S = load_stations(SPT); alt = {r['地点名']: float(r['標高(m)']) for r in csv.DictReader(open(SPT, encoding='utf-8-sig'))}; sn = lambda n: n.split('（')[0]
key = [tuple(sorted(p)) for p in zip(Z.warm, Z.cold)]; Z['key'] = key; Q = Z.groupby('key').agg(cross=('dT', 'size')).join(Z[ok].groupby('key').agg(n=('dT', 'size'), med=('dT', 'median'), km=('km', 'first'))).fillna(0); Q['pc'] = Q.n / H * 100; Q['rate'] = Q.n / Q.cross * 100; W = Z[ok].groupby(['key', 'warm']).size().unstack(fill_value=0); Q = Q.sort_values('n', ascending=False)
N = sorted({n for k in Z.key for n in k} | {n for n in S if n in set(Z.warm) | set(Z.cold)}); E, sea, px, py = load_dem(VW, DEM); X, Y = ({n: f(S[n][j]) for n in N} for f, j in ((px, 1), (py, 0)))
C = LinearSegmentedColormap.from_list('b', ['#a9cbf1', '#257de0', '#0d3f7d']); fig = plt.figure(figsize=(16.5, 9.6)); a = fig.add_axes([.02, .03, .5, .83]); a.imshow(sea.astype(float), cmap=ListedColormap(['#F6F4EE', '#DDE9F4']), extent=(0, E.shape[1], E.shape[0], 0), interpolation='nearest'); a.contour(np.arange(E.shape[1]), np.arange(E.shape[0]), np.where(sea, -1, np.nan_to_num(E)), levels=[200], colors='#c9b48f', linewidths=.8)
k0 = [k for k in Q.index[::-1] if Q.pc[k] < 1]; a.add_collection(LineCollection([[(X[u], Y[u]), (X[v], Y[v])] for u, v in k0], colors='#c4c4c4', lw=.9)); k1 = [k for k in Q.index[::-1] if Q.pc[k] >= 1]; vmax = Q.pc.max(); lc = LineCollection([[(X[u], Y[u]), (X[v], Y[v])] for u, v in k1], cmap=C, array=np.array([Q.pc[k] for k in k1]), lw=[1.2 + 7.5 * Q.pc[k] / vmax for k in k1], capstyle='round', zorder=3); lc.set_clim(0, vmax); a.add_collection(lc); a.scatter(X.values(), Y.values(), s=20, color='#191919', edgecolor='white', lw=.6, zorder=4)
for n in {n for k in Q.index[:15] for n in k}: a.annotate(sn(n), (X[n], Y[n]), xytext=(-5, 7) if sn(n) == '八王子' else (5, 5), ha='right' if sn(n) == '八王子' else 'left', textcoords='offset points', fontsize=12.5, zorder=6, path_effects=[pe.Stroke(linewidth=3.5, foreground='w'), pe.Normal()])
a.set_xlim(px(138.7), px(141.0)); a.set_ylim(min(py(34.85), E.shape[0]), py(37.0)); a.set_axis_off(); c = fig.colorbar(lc, cax=fig.add_axes([.052, .11, .012, .24])); c.set_label('5 ℃以上の時刻の割合(%)', fontsize=12); c.ax.yaxis.set_ticks_position('left'); c.ax.yaxis.set_label_position('left'); c.outline.set_visible(False)
R = Q.iloc[:15][::-1]; h = fig.add_axes([.655, .09, .32, .77]); y = np.arange(15); h.barh(y, R.pc, height=.68, color='#257de0'); h.set_yticks(y, [f'{sn(u)}(暖)〜{sn(v)}' for u, v in ((lambda w: (w, k[0] if k[1] == w else k[1]))(W.loc[[k]].iloc[0].idxmax()) for k in R.index)], fontsize=14); h.tick_params(length=0); h.grid(axis='x', color='#ececec', lw=.8); h.set_axisbelow(True); h.set_xlim(0, vmax * 1.32); h.spines['left'].set_visible(False)
for i, (p, m) in enumerate(zip(R.pc, R.med)): h.text(p + vmax * .015, i, f'{p:.0f}%(差 {m:.1f} ℃)', va='center', fontsize=12.5)
h.set_xlabel('線をはさんで5 ℃以上になる時刻の割合(%)'); h.set_title('多い組の上位15。(暖)= 暖かい側になることが多い地点', loc='left', fontsize=14)
top = Q.index[0]; fig.text(.02, .935, '線をはさんで5 ℃以上の差が最も多いのは、銚子〜香取。次は東京湾の北西側の組', fontsize=21, color='#191919'); fig.text(.02, .893, f'今の268事例の期間中、線がある{H:,}時刻のうちの割合。灰色の線 = 1%未満、茶色の線 = 標高200 m。差 = 5 ℃以上のときの中央値', fontsize=13, color='#555'); fig.savefig(f'{OUT}/pair5_where.png', dpi=120, facecolor='white')
Q['dalt'] = [abs(alt.get(sn(u), alt.get(u, np.nan)) - alt.get(sn(v), alt.get(v, np.nan))) for u, v in Q.index]; q = Q.iloc[:25].copy(); q.index = ['〜'.join(map(sn, k)) for k in q.index]; q['暖'] = [W.loc[[k]].iloc[0].idxmax() for k in Q.index[:25]]; q['暖の割合'] = [W.loc[[k]].iloc[0].max() / W.loc[[k]].iloc[0].sum() for k in Q.index[:25]]; print(q.round(2).to_string()); print('組の数', len(Q), '上位15組が占める割合', round(Q.n[:15].sum() / Q.n.sum(), 2), '上位15の標高差 50 m以上', (Q.dalt[:15] >= 50).sum()); n = pd.concat([Z.warm[ok], Z.cold[ok]]).map(sn).value_counts(); print('地点ごと 暖', Z.warm[ok].map(sn).value_counts()[:8].to_dict(), '寒', Z.cold[ok].map(sn).value_counts()[:8].to_dict())
