"""観測点を抜いた検出(kanto_thinning.py の結果)のまとめと、1地点ずつ隠した気温の予測誤差(先生の助言①)。

【1地点ずつ隠す確かめ】 各地点を除いた残りの地点から、同じ補間でその地点の気温を求め、観測値と比べる。
        対象は11〜3月の全時刻(60地点すべてに観測値がある時刻)と、そのうち226事例の期間中。
        誤差(二乗平均の平方根)を、最寄りの3地点までの平均距離と比べる。外周の地点は外挿になるので分けて示す。
出力: <data>/thinning/summary.md、loo_temperature.csv、compare.csv、<figures>/4_compare/thinning_maps.png、thinning_loo.png
使い方: python3 kanto_thinning_summary.py <hourly.pkl> <stations.csv> <data> <figures> <viewer> <標高タイルのフォルダ>
"""
import sys
import numpy as np, pandas as pd
import kanto_thinning as M          # 引数の1〜3番目は同じ
import kanto_grid as K
from scipy.interpolate import RBFInterpolator
from scipy.spatial import ConvexHull
from scipy import stats
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'IPAGothic'
D, Fg = sys.argv[3], sys.argv[4]; S = M.S; names = M.ALL; xy = K.station_xy(S, names); O = f'{D}/thinning'
E = pd.read_csv(f'{O}/thinning_events.csv', parse_dates=['start', 'end']); Z = np.load(f'{O}/maps.npz')
base = E[(E.set == 'base') & (E.thr == 'fixed')]
LAB = dict(base='今(60地点)', dense='密な所の6地点を抜く', sparse_in='内側の疎な所の6地点を抜く', sparse='疎な所の6地点を抜く(端を含む)')

# 1地点ずつ隠す
T = np.concatenate([M.DATA[y][1] for y in M.DATA]); tt = pd.DatetimeIndex(np.concatenate([M.DATA[y][0].values for y in M.DATA]))
ok = np.isfinite(T).all(1); ine = np.zeros(len(tt), bool)
for s, e in zip(base.start, base.end): ine |= (tt >= s) & (tt <= e)
hull = set(ConvexHull(xy).vertices); rows = []
for i, n in enumerate(names):
    o = [j for j in range(len(names)) if j != i]
    w = RBFInterpolator(xy[o], np.eye(len(o)), kernel='thin_plate_spline', smoothing=K.SMOOTH)(xy[i:i + 1])[0]
    r = T[:, o] @ w - T[:, i]
    rows.append(dict(station=n, lat=S[n][0], lon=S[n][1], near3_km=M.DENS[n], hull=i in hull, rmse=np.sqrt(np.mean(r[ok] ** 2)), rmse_event=np.sqrt(np.mean(r[ok & ine] ** 2)), bias=r[ok].mean()))
L = pd.DataFrame(rows).sort_values('near3_km'); L.round(2).to_csv(f'{O}/loo_temperature.csv', index=False)
IN = L[~L.hull].copy(); IN['density'] = pd.qcut(IN.near3_km, 3, labels=['密', '中', '疎'])

# 組ごとの比較
mb = Z['base|fixed']; kb = Z['base|mask']; lat = K.LAT; R = []; ns = int(np.floor((35.8 - lat[0]) / 0.05 + 1e-6))
for (k, m), g in E.groupby(['set', 'thr'], sort=False):
    mp = Z[f'{k}|{m}']; c = kb & Z[f'{k}|mask']; q = c & ((mb >= 10) | (mp >= 10)); iy, ix = np.unravel_index(mp.argmax(), mp.shape)
    hit = sum(((g.start <= e) & (g.end >= s)).any() for s, e in zip(base.start, base.end)); back = sum(((base.start <= e) & (base.end >= s)).any() for s, e in zip(g.start, g.end))
    R.append(dict(set=k, thr=m, n=len(g), hit=hit / len(base) * 100, new=len(g) - back, cells=int(c.sum()), r=np.corrcoef(mb[c], mp[c])[0, 1],
                  top_lat=lat[iy], top_lon=K.LON[ix], top_n=int(mp.max()), south=mp[:ns + 1].sum() / mp.sum() * 100, absdiff=np.median(np.abs(mp[q] - mb[q]) / mb[q].clip(1)) * 100))
C = pd.DataFrame(R); C.round(3).to_csv(f'{O}/compare.csv', index=False)
SN = pd.read_csv(f'{O}/thinning_sets.csv').set_index('set')
rnd = C[C.set.str.startswith('random') & (C.thr == 'fixed')]
md = ['# 観測点を抜いた確かめ(先生の助言①、16冬の11〜3月)', '', 'しきい値は 21.6 ℃/100 km に固定。「上位5%を選び直し」は、抜いた後の地点で上位5%を求め直した場合。', '',
      '| 組 | しきい値 | 事例数 | 今の226事例が残る割合 | 新しく増えた事例 | 地図の相関 | 一番多いセル | 35.8°Nより南 | 比べたセル |', '|---|---|---|---|---|---|---|---|---|']
fmt = lambda r, nm, th: f'| {nm} | {th} | {r.n} | {r.hit:.0f}% | {r.new} | {r.r:.2f} | {r.top_lat:.2f}°N {r.top_lon:.2f}°E({r.top_n}) | {r.south:.0f}% | {r.cells} |'
for k in LAB:
    for r in C[C.set == k].itertuples(): md.append(fmt(r, LAB[k], '21.6' if r.thr == 'fixed' else f'上位5%を選び直し({SN.thr_top5[k]:.1f})'))
md += ['', f'無作為に6地点を抜いた{len(rnd)}通り(21.6 に固定。最小〜中央〜最大): 事例数 {rnd.n.min()}〜{rnd.n.median():.0f}〜{rnd.n.max()}、残る割合 {rnd.hit.min():.0f}〜{rnd.hit.median():.0f}〜{rnd.hit.max():.0f}%、'
       f'地図の相関 {rnd.r.min():.2f}〜{rnd.r.median():.2f}〜{rnd.r.max():.2f}、35.8°Nより南 {rnd.south.min():.0f}〜{rnd.south.median():.0f}〜{rnd.south.max():.0f}%',
       '一番多いセル: ' + '、'.join(f'{a:.2f}°N {b:.2f}°E {n}通り' for (a, b), n in rnd.groupby(['top_lat', 'top_lon']).size().sort_values(ascending=False).items()), '', '抜いた地点:']
md += [f'- {LAB[k]}: {SN.removed[k]}' for k in ('dense', 'sparse_in', 'sparse')]
rs = [k for k in SN.index if k.startswith('random')]; B = base.reset_index(drop=True)
HIT = np.array([[((g.start <= e) & (g.end >= s)).any() for s, e in zip(B.start, B.end)] for g in (E[(E.set == k) & (E.thr == 'fixed')] for k in rs)])
B['dur'] = ((B.end - B.start) / pd.Timedelta('1h')).astype(int) + 1; B['stay'] = HIT.mean(0) * 100
B[['start', 'end', 'dur', 'stay']].to_csv(f'{O}/event_robustness.csv', index=False)
md += ['', f'## 事例ごとの残りやすさ(無作為の{len(rs)}通りのうち何%で残るか)', '', f'すべてで残る {(B.stay == 100).sum()}事例、80%以上 {(B.stay >= 80).sum()}事例、50%未満 {(B.stay < 50).sum()}事例', '', '| 続いた時間 | 事例数 | 残る割合の平均 |', '|---|---|---|']
md += [f'| {l} | {len(g)} | {g.stay.mean():.0f}% |' for l, g in B.groupby(pd.cut(B.dur, [5, 6, 8, 12, 999], labels=['6時間', '7〜8時間', '9〜12時間', '13時間以上']), observed=True)]
nn = rnd.set_index('set').n
md += ['', '抜いた中にその地点が入っているときの事例数の平均(3通り以上に入っている地点、少ない順): ' + '、'.join(f'{a} {b:.0f}({c}通り)' for b, a, c in sorted((nn[[k for k in rs if x in M.SETS[k]]].mean(), x, sum(x in M.SETS[k] for k in rs)) for x in names if sum(x in M.SETS[k] for k in rs) >= 3)[:6]),
       f'千葉が入っている {sum("千葉" in M.SETS[k] for k in rs)}通りの平均 {nn[[k for k in rs if "千葉" in M.SETS[k]]].mean():.0f}、入っていない組の平均 {nn[[k for k in rs if "千葉" not in M.SETS[k]]].mean():.0f}']
md += ['', '## 1地点ずつ隠して気温を当てたときの誤差(℃)', '', '内側の地点(外周を除く)を、最寄り3地点までの平均距離で3等分', '', '| | 地点数 | 平均距離 (km) | 全時刻 | 226事例の期間 |', '|---|---|---|---|---|']
md += [f'| {k} | {len(g)} | {g.near3_km.median():.0f} | {g.rmse.median():.2f} | {g.rmse_event.median():.2f} |' for k, g in IN.groupby('density', observed=True)]
g = L[L.hull]; md += [f'| 外周 | {len(g)} | {g.near3_km.median():.0f} | {g.rmse.median():.2f} | {g.rmse_event.median():.2f} |']
sr, sp = stats.spearmanr(IN.near3_km, IN.rmse); sr2, sp2 = stats.spearmanr(IN.near3_km, IN.rmse_event)
md += ['', f'内側の地点で、平均距離と誤差の順位相関: 全時刻 {sr:.2f}(p={sp:.3f})、事例の期間 {sr2:.2f}(p={sp2:.3f})', '事例の期間の誤差が大きい地点: ' + '、'.join(f'{r.station} {r.rmse_event:.1f}{"(外周)" if r.hull else ""}' for r in L.sort_values('rmse_event', ascending=False).head(10).itertuples())]
open(f'{O}/summary.md', 'w').write('\n'.join(md) + '\n'); print('\n'.join(md))

# 図1: 地図
from kanto_dem import load_dem
import json, math
_, sea, _, _ = load_dem(sys.argv[5], sys.argv[6]); meta = json.load(open(f'{sys.argv[5]}/events.json')); Zm = 2 ** meta['zoom']   # 海岸線
SLO = (np.arange(sea.shape[1])[::4] / 256 + meta['tx0']) / Zm * 360 - 180
SLA = np.degrees(np.arctan(np.sinh(math.pi * (1 - 2 * (np.arange(sea.shape[0])[::4] / 256 + meta['ty0']) / Zm)))); SEA = sea[::4, ::4].astype(float)
LX = [K.LON[0] - .025, K.LON[-1] + .025]; LY = [lat[0] - .025, lat[-1] + .025]
fig, ax = plt.subplots(2, 4, figsize=(19, 11), layout='constrained'); vmax = mb.max(); LO = dict(zip(names, [S[n][1] for n in names])); LA = dict(zip(names, [S[n][0] for n in names]))
EX = {}
def show(a, z, mask, cmap, v0, v1, ttl, gone=()):
    im = a.imshow(np.where(mask, z, np.nan), origin='lower', extent=LX + LY, cmap=cmap, vmin=v0, vmax=v1, aspect=1 / np.cos(np.radians(36)))
    a.plot([LO[n] for n in names if n not in gone], [LA[n] for n in names if n not in gone], 'o', ms=2.5, color='#333333')
    if len(gone): a.plot([LO[n] for n in gone], [LA[n] for n in gone], 'x', ms=9, mew=2.4, color='#111111')
    a.contour(SLO, SLA, SEA, levels=[.5], colors='#5b6b7a', linewidths=.8)
    a.axhline(35.8, color='#888888', lw=.7, ls=':'); a.set_title(ttl, fontsize=11.5); a.set_xlim(*LX); a.set_ylim(*LY); a.tick_params(labelsize=8); return im
for a, k in zip(ax[0], LAB):
    r = C[(C.set == k) & (C.thr == 'fixed')].iloc[0]
    im = show(a, Z[f'{k}|fixed'], Z[f'{k}|mask'], 'YlOrRd', 0, vmax, f'{LAB[k]}\n{r.n}事例' + ('' if k == 'base' else f'、地図の相関 {r.r:.2f}'), M.SETS[k])
fig.colorbar(im, ax=ax[0, 3], label='事例数(0.05°セルごと)', shrink=.8)
for a, k in zip(ax[1][:3], ('dense', 'sparse_in', 'sparse')):
    im = show(a, Z[f'{k}|fixed'] - mb, Z[f'{k}|mask'] & kb, 'RdBu_r', -40, 40, f'{LAB[k]}\n(抜いた後 − 今)', M.SETS[k])
RM = np.stack([np.where(Z[f'{k}|mask'], Z[f'{k}|fixed'], np.nan) for k in rnd.set]); rg = np.nanpercentile(RM, 90, 0) - np.nanpercentile(RM, 10, 0)
im2 = show(ax[1][3], rg, kb, 'Purples', 0, 40, f'無作為に6地点を抜いた{len(rnd)}通りの幅\n(90% − 10%の事例数)')
fig.colorbar(im, ax=ax[1, 2], label='事例数の差', shrink=.8); fig.colorbar(im2, ax=ax[1][3], label='事例数の幅', shrink=.8)
fig.savefig(f'{Fg}/4_compare/thinning_maps.png', dpi=80, bbox_inches='tight'); plt.close(fig)
# 図2: 隠した地点の誤差
fig, ax = plt.subplots(1, 2, figsize=(13, 6))
ax[0].contour(SLO, SLA, SEA, levels=[.5], colors='#5b6b7a', linewidths=.8)
sc = ax[0].scatter(L.lon, L.lat, c=L.rmse_event, s=120, cmap='YlOrRd', vmin=0.5, vmax=3, edgecolor='#444444', lw=.6)
for r in L.itertuples(): ax[0].annotate(r.station.split('（')[0], (r.lon, r.lat), xytext=(5, 5), textcoords='offset points', fontsize=7)
ax[0].set_aspect(1 / np.cos(np.radians(36))); ax[0].set_title('隠した地点の気温の誤差(226事例の期間)'); fig.colorbar(sc, ax=ax[0], label='誤差 (℃)', shrink=.8)
for h, c, l in ((False, '#257de0', '内側の地点'), (True, '#8a8f98', '外周の地点(外挿)')):
    q = L[L.hull == h]; ax[1].plot(q.near3_km, q.rmse_event, 'o', ms=7, color=c, label=l)
ax[1].set_xlabel('最寄りの3地点までの平均距離 (km)'); ax[1].set_ylabel('気温の誤差 (℃)'); ax[1].set_ylim(0); ax[1].legend(frameon=False); ax[1].spines[['top', 'right']].set_visible(False)
ax[1].set_title(f'観測点の密度と誤差(内側の順位相関 {sr2:.2f})'); fig.tight_layout(); fig.savefig(f'{Fg}/4_compare/thinning_loo.png', dpi=90)
