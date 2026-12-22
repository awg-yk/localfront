"""場所ごとの速度・停滞の地図を、分け方2通りで比べる(先生の助言⑤: 暖気移流・寒気移流は 2 km/h 以上)。

(A) 線全体で分ける(今の地図、kanto_speed_map_bytype.py): 3時間の区切りごとに、線の全部の点の速度の中央値が ±2 km/h 以上かで分ける。
    全体は動いていても、ほとんど動かない点が混ざるので、2 km/h 未満のセルが出る。
(B) 場所ごとに分ける: 線の点ごとに、その点の速度が +2 以上なら前進(暖気移流)、−2 以下なら後退(寒気移流)、間なら停滞とする。
セルの値はどちらも同じ数え方: 速さ = 事例ごとの中央値 → 事例の中央値(5事例以上のセル)、停滞 = 停滞した点があった事例の数。
出力: <data>/speed_map_bypoint.csv、speed_map_bypoint.md、<figures>/3_speed/speed_map_bypoint.png(上段A・下段B)
使い方: python3 kanto_speed_map_bypoint.py <data> <figures> <viewer> <標高タイルのフォルダ>
"""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from kanto_dem import load_dem, draw_relief
plt.rcParams['font.family'] = 'IPAGothic'
D, Fg, VW, DEM = sys.argv[1:5]; V0 = 2.0
P = pd.read_csv(f'{D}/speed_points_w3.csv.gz'); N = pd.read_csv(f'{D}/speed_spans.csv').event.nunique()
P['vs'] = P.groupby(['event', 't']).v.transform('median')
cut = lambda v: np.where(v >= V0, 'adv', np.where(v <= -V0, 'ret', 'stall'))
P['A'], P['B'] = cut(P.vs), cut(P.v)
P['clat'] = (np.round(P.lat / 0.05) * 0.05).round(2); P['clon'] = (np.round(P.lon / 0.05) * 0.05).round(2)
JP = dict(adv='暖気移流(冷たい側へ)', stall='停滞', ret='寒気移流(暖かい側へ)')

def cells(k):
    out = []
    for ty in ('adv', 'ret'):
        g = P[P[k] == ty].groupby(['clat', 'clon', 'event']).v.median().abs().reset_index().groupby(['clat', 'clon']).agg(n_events=('event', 'size'), value=('v', 'median')).reset_index()
        g = g[g.n_events >= 5]; g['type'] = ty; out.append(g)
    g = P[P[k] == 'stall'].groupby(['clat', 'clon']).event.nunique().rename('n_events').reset_index(); g['value'] = g.n_events.astype(float); g['type'] = 'stall'; out.append(g)
    return pd.concat(out).assign(method=k)
C = pd.concat([cells('A'), cells('B')]); C['value'] = C.value.round(2); C.to_csv(f'{D}/speed_map_bypoint.csv', index=False)
REG = {'関東全体': lambda d: d.lat > 0, '36.0°N以北': lambda d: d.lat >= 36.0, '埼玉・東京の北部': lambda d: (d.lat >= 35.75) & (d.lat < 36.0) & (d.lon < 140.0),
       '東京湾の北岸〜千葉県北西部': lambda d: (d.lat >= 35.55) & (d.lat < 35.75) & (d.lon >= 139.75) & (d.lon < 140.2), '東京・神奈川': lambda d: (d.lat >= 35.3) & (d.lat < 35.75) & (d.lon < 139.75),
       '千葉県東部・九十九里': lambda d: (d.lat >= 35.3) & (d.lat < 35.9) & (d.lon >= 140.2), '房総半島の南部': lambda d: d.lat < 35.3}
md = [f'# 速度の分け方の比較({N}事例、3時間の移動)', '', 'A = 線全体の速度で分ける(今の地図)、B = 場所(点)ごとの速度で分ける', '', '## 点の割合', '', '| | A | B |', '|---|---|---|']
md += [f'| {JP[t]} | {(P.A == t).mean() * 100:.0f}% | {(P.B == t).mean() * 100:.0f}% |' for t in JP]
md += ['', f'A と B で同じ分類になる点: {(P.A == P.B).mean() * 100:.0f}%', '', '## 地図', '', '| | A | B | 同じセルでの相関 | 値の差(B − A、中央値) |', '|---|---|---|---|---|']
for t in JP:
    a, b = (C[(C.method == m) & (C.type == t)].set_index(['clat', 'clon']).value for m in 'AB'); j = pd.concat([a, b], axis=1, keys=['A', 'B']).dropna()
    e = lambda x: f'{len(x)}セル、中央値 {x.median():.1f}' + ('' if t == 'stall' else f'、2 km/h未満 {(x < 2).sum()}セル')
    md.append(f'| {JP[t]} | {e(a)} | {e(b)} | {j.A.corr(j.B):.2f} | {(j.B - j.A).median():+.1f} |')
    if t == 'stall': md_top = [f'- 停滞が一番多いセル: ' + '、'.join(f'{m} {x.idxmax()[0]:.2f}°N {x.idxmax()[1]:.2f}°E({x.max():.0f}事例)' for m, x in (('A', a), ('B', b))),
                               f'- 停滞の多い上位10%のセルのうち、A と B で共通: {len(set(a.nlargest(len(a) // 10).index) & set(b.nlargest(len(a) // 10).index)) / (len(a) // 10) * 100:.0f}%']
# 地域ごとの速さと95%の幅(16冬を選び直し2000回、kanto_bootstrap.py と同じ方法)
SP = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start']); w0 = (np.where(SP.start.dt.month >= 11, SP.start.dt.year, SP.start.dt.year - 1) - 2009); WI = dict(zip(SP.event, w0))
WW = np.random.default_rng(20261222).multinomial(16, np.ones(16) / 16, size=2000)
def boot(e):
    v = e.values; o = np.argsort(v); v = v[o]; c = np.cumsum(WW[:, [WI[x] for x in e.index[o]]], 1); T = c[:, -1:]
    return (v[np.minimum((c < T / 2 + 1e-9).sum(1), len(v) - 1)] + v[np.minimum((c < T / 2 - 1e-9).sum(1), len(v) - 1)]) / 2
md += [''] + md_top + ['', '## 地域ごとの速さ(km/h、事例ごとの中央値の中央値、( )は95%の幅)', '', '| 地域 | 分け方 | 暖気移流 | 寒気移流 | 寒気 − 暖気 |', '|---|---|---|---|---|']
for nm, f in REG.items():
    for k in 'AB':
        e = [P[(P[k] == t) & f(P)].groupby('event').v.median().abs() for t in ('adv', 'ret')]; b = [boot(x) for x in e]; q = lambda x: np.percentile(x, [2.5, 97.5]); d = q(b[1] - b[0])
        md.append(f'| {nm} | {k} | ' + ' | '.join(f'{x.median():.1f}({q(y)[0]:.1f}〜{q(y)[1]:.1f})、{len(x)}事例' for x, y in zip(e, b)) + f' | {e[1].median() - e[0].median():+.1f}({d[0]:+.1f}〜{d[1]:+.1f}) |')
open(f'{D}/speed_map_bypoint.md', 'w').write('\n'.join(md) + '\n'); print('\n'.join(md))

E, sea, px, py = load_dem(VW, DEM); x0, x1 = px(C.clon.min() - .1), px(C.clon.max() + .1); y0, y1 = py(C.clat.max() + .08), py(C.clat.min() - .08)
fig, ax = plt.subplots(2, 3, figsize=(16.5, 13), layout='constrained'); hs = C[C.type == 'stall'].value.max()
for i, (k, l) in enumerate((('A', 'A 線全体で分ける(今)'), ('B', 'B 場所ごとに分ける'))):
    for a, t, cm, hi in zip(ax[i], JP, ('Reds', 'Purples', 'Blues'), (10, hs, 10)):
        c = C[(C.method == k) & (C.type == t)]; draw_relief(a, E, sea); cmap, nr = plt.get_cmap(cm), plt.Normalize(0, hi)
        for r in c.itertuples():
            if t == 'stall' and r.value < 10: continue
            xa, xb, ya, yb = px(r.clon - .025), px(r.clon + .025), py(r.clat + .025), py(r.clat - .025); a.add_patch(plt.Rectangle((xa, ya), xb - xa, yb - ya, color=cmap(nr(r.value)), alpha=.75, lw=0))
            if t != 'stall' and r.value < 2: a.plot((xa + xb) / 2, (ya + yb) / 2, 'x', color='#111111', ms=5, mew=1.2)
        a.set_xlim(x0, x1); a.set_ylim(y1, y0); a.set_xticks([]); a.set_yticks([]); a.set_title(f'{l}\n{JP[t]}' + ('の事例数(10以上)' if t == 'stall' else 'の速さ'), fontsize=14)
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=nr, cmap=cmap), ax=a, shrink=.75); cb.set_label('事例数' if t == 'stall' else 'km/h', fontsize=12)
fig.suptitle('× = 2 km/h 未満のセル。灰色の濃淡と線 = 標高(50・100・200 m)', fontsize=13); fig.savefig(f'{Fg}/3_speed/speed_map_bypoint.png', dpi=80)
