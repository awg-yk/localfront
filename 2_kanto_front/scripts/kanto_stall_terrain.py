"""停滞の帯と地形・海岸線の関係(145事例、時別値、3時間の区切り)。

標高: 国土地理院の標高タイル(DEM10B、ズーム10、約120 m間隔)。海 = 値のない画素のうち、画像の端につながるもの(湖沼は陸とする)。
セル(0.05°)ごとに: 平均標高、セルの中心から最も近い海までの距離、その海の区分(東京湾 / 相模湾 / 太平洋(九十九里・鹿島灘))。
前線: kanto_speed_map_bytype.py と同じ分け方(3時間の区切りを線全体の速度の中央値で 前進・停滞・後退)。
  通った事例 = そのセルを前線の線が通った事例の数(動き方を問わない)、停滞の事例 = 停滞した区切りの線が通った事例の数、
  停滞の割合 = 停滞の事例 ÷ 通った事例(5事例以上通ったセル)。
出力: <data>/stall_terrain_cells.csv、<data>/stall_terrain_summary.md、<figures>/stall_terrain.png
使い方: python3 kanto_stall_terrain.py <data> <figures> <viewer> <標高タイルのフォルダ>
"""
import sys, json, math, glob
import numpy as np, pandas as pd
from scipy import ndimage
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D, Fg, VW, DEM = sys.argv[1:5]
meta = json.load(open(f'{VW}/events.json')); Z = 2 ** meta['zoom']; TX0, TY0 = meta['tx0'], meta['ty0']
NXT, NYT = meta['w'] // 256, meta['h'] // 256
E = np.full((NYT * 256, NXT * 256), np.nan)
for i in range(NXT):
    for j in range(NYT):
        f = f'{DEM}/10_{TX0 + i}_{TY0 + j}.txt'
        try:
            rows = [l.strip().split(',') for l in open(f) if l.strip()]
            if len(rows) == 256: E[j * 256:(j + 1) * 256, i * 256:(i + 1) * 256] = np.array([[np.nan if v == 'e' else float(v) for v in r] for r in rows])
        except (OSError, ValueError): pass
nod = np.isnan(E); lab, _ = ndimage.label(nod)
edge = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]); edge = edge[edge > 0]
sea = np.isin(lab, edge)
PIX = 40075.0 * math.cos(math.radians(35.8)) / (Z * 256)          # km / 画素
dist, (iy, ix) = ndimage.distance_transform_edt(~sea, return_indices=True)
px = lambda lon: ((lon + 180) / 360 * Z - TX0) * 256
py = lambda lat: ((1 - np.log(np.tan(np.radians(lat)) + 1 / np.cos(np.radians(lat))) / math.pi) / 2 * Z - TY0) * 256
lon_of = lambda x: (x / 256 + TX0) / Z * 360 - 180
lat_of = lambda y: np.degrees(np.arctan(np.sinh(math.pi * (1 - 2 * (y / 256 + TY0) / Z))))

def coast_name(la, lo):
    if lo < 139.62 and la < 35.45: return '相模湾'
    if 139.6 <= lo <= 140.15 and 35.0 <= la <= 35.72: return '東京湾'
    return '太平洋'

P = pd.read_csv(f'{D}/speed_points_w3.csv.gz', parse_dates=['t'])
P = P.join(P.groupby(['event', 't']).v.median().rename('vs'), on=['event', 't'])
P['clat'] = (np.round(P.lat / 0.05) * 0.05).round(2); P['clon'] = (np.round(P.lon / 0.05) * 0.05).round(2)
allc = P.groupby(['clat', 'clon']).event.nunique().rename('n_pass')
stc = P[P.vs.abs() < 2].groupby(['clat', 'clon']).event.nunique().rename('n_stall')
C = pd.concat([allc, stc], axis=1).fillna(0).reset_index()
rows = []
for r in C.itertuples():
    xa, xb = int(px(r.clon - 0.025)), int(px(r.clon + 0.025)); ya, yb = int(py(r.clat + 0.025)), int(py(r.clat - 0.025))
    xc, yc = int(px(r.clon)), int(py(r.clat))
    box = E[ya:yb, xa:xb]; land = ~sea[ya:yb, xa:xb]
    near = (lat_of(iy[yc, xc] + 0.5), lon_of(ix[yc, xc] + 0.5))
    rows.append(dict(elev=float(np.nanmean(np.where(land, box, np.nan))) if land.any() else np.nan, land_frac=float(land.mean()),
                     coast_km=float(dist[yc, xc] * PIX), coast=coast_name(*near)))
C = pd.concat([C, pd.DataFrame(rows)], axis=1)
C['stall_share'] = np.where(C.n_pass >= 5, C.n_stall / C.n_pass * 100, np.nan)
C.round(3).to_csv(f'{D}/stall_terrain_cells.csv', index=False)

L = ['# 停滞の帯と地形・海岸線(145事例、3時間の区切り)', '', 'セルは前線の線が5事例以上通った0.05°セル。値は中央値。', '']
V = C[C.n_pass >= 5].copy()
V['距離'] = pd.cut(V.coast_km, [-0.1, 5, 10, 20, 30, 50, 200], labels=['0〜5 km', '5〜10', '10〜20', '20〜30', '30〜50', '50 km以上'])
V['標高'] = pd.cut(V.elev, [-50, 10, 30, 60, 100, 2000], labels=['10 m未満', '10〜30', '30〜60', '60〜100', '100 m以上'])
for col in ('距離', '標高'):
    g = V.groupby(col, observed=True).agg(セル=('n_pass', 'size'), 通った事例=('n_pass', 'median'), 停滞の事例=('n_stall', 'median'), 停滞の割合=('stall_share', 'median')).round(1)
    L += [f'## 海岸からの{col}' if col == '距離' else f'## {col}', '', '| ' + col + ' | ' + ' | '.join(g.columns) + ' |', '|' + '---|' * (len(g.columns) + 1)]
    L += ['| ' + str(i) + ' | ' + ' | '.join(str(v) for v in r) + ' |' for i, r in zip(g.index, g.values)] + ['']
g = V[V.coast_km <= 30].groupby(['coast', '距離'], observed=True).agg(セル=('n_pass', 'size'), 停滞の事例=('n_stall', 'median'), 停滞の割合=('stall_share', 'median')).round(1)
L += ['## 海の区分ごと(海岸から30 km以内)', '', '| 海 | 距離 | セル | 停滞の事例 | 停滞の割合 |', '|---|---|---|---|---|']
L += [f'| {a} | {b} | ' + ' | '.join(str(v) for v in r) + ' |' for (a, b), r in zip(g.index, g.values)] + ['']
sp = V[['n_stall', 'stall_share', 'coast_km', 'elev']].corr(method='spearman').round(2)
L += ['## 順位相関', '', f'- 停滞の事例 と 海岸からの距離: {sp.loc["n_stall", "coast_km"]}、標高: {sp.loc["n_stall", "elev"]}',
      f'- 停滞の割合 と 海岸からの距離: {sp.loc["stall_share", "coast_km"]}、標高: {sp.loc["stall_share", "elev"]}', '']
open(f'{D}/stall_terrain_summary.md', 'w').write('\n'.join(L)); print('\n'.join(L))

# 図
x0, x1 = px(C.clon.min() - 0.15), px(C.clon.max() + 0.15); y0, y1 = py(C.clat.max() + 0.12), py(C.clat.min() - 0.12)
fig = plt.figure(figsize=(18, 8)); ax = fig.add_axes([0.02, 0.05, 0.42, 0.85])
rel = np.where(sea, np.nan, np.nan_to_num(E, nan=0))
ax.imshow(np.where(sea, 1, np.nan), cmap='Blues', vmin=0, vmax=3, extent=(0, E.shape[1], E.shape[0], 0))
im = ax.imshow(rel, cmap='terrain', vmin=-60, vmax=400, extent=(0, E.shape[1], E.shape[0], 0))
cs = ax.contour(np.arange(E.shape[1]), np.arange(E.shape[0]), np.where(sea, 0, dist * PIX), levels=[10, 20, 30], colors='steelblue', linewidths=0.8, linestyles='--')
ax.clabel(cs, fmt='%d km', fontsize=8)
S = C[C.n_stall >= 1]; vmax = S.n_stall.max()
for r in S.itertuples():
    if r.n_stall < 15: continue
    xa, xb = px(r.clon - 0.025), px(r.clon + 0.025); ya, yb = py(r.clat + 0.025), py(r.clat - 0.025)
    ax.add_patch(plt.Rectangle((xa, ya), xb - xa, yb - ya, facecolor=plt.cm.Purples(0.35 + 0.65 * r.n_stall / vmax), alpha=0.75, lw=0))
ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.set_xticks([]); ax.set_yticks([])
ax.set_title('Stall cells (>= 15 events, purple) over elevation (m)\ndashed: 10 / 20 / 30 km from the sea', fontsize=11)
fig.colorbar(im, ax=ax, shrink=0.6, label='elevation (m)')
lab_d = ['0-5', '5-10', '10-20', '20-30', '30-50', '50+']
for k, (col, labs, xl) in enumerate((('距離', lab_d, 'distance from the sea (km)'), ('標高', ['<10', '10-30', '30-60', '60-100', '100+'], 'cell mean elevation (m)'))):
    a = fig.add_axes([0.5 + 0.25 * k, 0.12, 0.21, 0.7])
    g = V.groupby(col, observed=True).agg(s=('n_stall', 'median'), sh=('stall_share', 'median'), n=('n_pass', 'size'))
    xs = np.arange(len(g)); a.bar(xs, g.s.values, color='#6a51a3', width=0.6)
    for x, (s_, sh, n) in zip(xs, g.values): a.text(x, s_ + 0.4, f'{sh:.0f}%\n(n={n})', ha='center', fontsize=8)
    a.set_xticks(xs); a.set_xticklabels(labs[:len(g)]); a.set_xlabel(xl); a.set_ylim(0, g.s.max() * 1.35)
    a.set_ylabel('stalled events per cell (median)' if k == 0 else '')
    a.set_title('Stalled events per cell\nlabel: share of passing events that stalled', fontsize=10)
fig.savefig(f'{Fg}/3_speed/stall_terrain.png', dpi=100)
