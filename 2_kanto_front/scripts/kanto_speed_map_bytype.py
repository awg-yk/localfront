"""前線の動き方で3つに分けた、場所ごとの速度・停滞の地図(明瞭な前線の事例、時別値、3時間の移動)。

kanto_speed_map.py の点ごとの移動(speed_points_w3.csv.gz)を使う。
【分け方】 3時間の区切り(事例 × 時刻)ごとに、前線の線の全部の点の速度の中央値で分ける。
  前進 = +2 km/h 以上(暖かい側から冷たい側へ。暖かい空気が押し込む)
  停滞 = −2〜+2 km/h
  後退 = −2 km/h 以下(冷たい側から暖かい側へ。冷たい空気が押し出す)
【地図】 0.05°のセルごと。
  前進・後退: そのセルを通った点の速さ(|速度|)を、事例ごとに中央値 → 事例の中央値。5事例以上のセルだけ描く。
  停滞: 停滞した区切りの前線の線がそのセルを通った事例の数(1事例で何時間通っても1回)。
出力: <data>/speed_map_bytype.csv、<figures>/speed_map_bytype.png
使い方: python3 kanto_speed_map_bytype.py <data> <figures> <viewer> [<標高タイルのフォルダ>]
  標高タイルのフォルダを渡すと、背景を標高にした図(<figures>/speed_map_bytype_relief.png)も作る。
"""
import sys, json, math
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D, Fg, VW = sys.argv[1:4]; DEM = sys.argv[4] if len(sys.argv) > 4 else None
P = pd.read_csv(f'{D}/speed_points_w3.csv.gz', parse_dates=['t'])
NEV = pd.read_csv(f'{D}/speed_spans.csv').event.nunique()   # 事例数(図と表の題に使う)
step = P.groupby(['event', 't']).v.median().rename('vs')
P = P.join(step, on=['event', 't'])
P['type'] = np.where(P.vs >= 2, 'adv', np.where(P.vs <= -2, 'ret', 'stall'))
P['clat'] = (np.round(P.lat / 0.05) * 0.05).round(2); P['clon'] = (np.round(P.lon / 0.05) * 0.05).round(2)
S = step.to_frame(); S['type'] = np.where(S.vs >= 2, 'adv', np.where(S.vs <= -2, 'ret', 'stall'))
print('3時間の区切りの数', S.type.value_counts().to_dict(), ' 事例の数', S.reset_index().groupby('type').event.nunique().to_dict())
out = []
for ty in ('adv', 'ret'):
    E = P[P.type == ty].groupby(['clat', 'clon', 'event']).v.median().abs().reset_index()
    c = E.groupby(['clat', 'clon']).agg(n_events=('event', 'size'), value=('v', 'median')).reset_index()
    c = c[c.n_events >= 5]; c['type'] = ty; out.append(c)
c = P[P.type == 'stall'].groupby(['clat', 'clon']).event.nunique().rename('n_events').reset_index()
c['value'] = c.n_events; c['type'] = 'stall'; out.append(c)
C = pd.concat(out); C['value'] = C.value.round(2); C.to_csv(f'{D}/speed_map_bytype.csv', index=False)

# 地域ごと
REG = {'茨城の内陸': lambda d: d.lat >= 36.0,
       '埼玉・東京の北部': lambda d: (d.lat >= 35.75) & (d.lat < 36.0) & (d.lon < 140.0),
       '東京湾の北岸〜千葉県北西部': lambda d: (d.lat >= 35.55) & (d.lat < 35.75) & (d.lon >= 139.75) & (d.lon < 140.2),
       '東京・神奈川': lambda d: (d.lat >= 35.3) & (d.lat < 35.75) & (d.lon < 139.75),
       '千葉県東部・九十九里': lambda d: (d.lat >= 35.3) & (d.lat < 35.9) & (d.lon >= 140.2),
       '房総半島の南部': lambda d: d.lat < 35.3}
rows = []
for k, f in REG.items():
    r = dict(地域=k)
    for ty, jp in (('adv', '前進'), ('stall', '停滞'), ('ret', '後退')):
        x = P[(P.type == ty) & f(P)]; e = x.groupby('event').v.median().abs()
        r[f'{jp}の事例'] = len(e)
        if ty != 'stall': r[f'{jp}の速さ'] = round(float(e.median()), 1) if len(e) else np.nan
        r[f'{jp}の時間'] = int(x.groupby(['event', 't']).ngroups) * 3
    rows.append(r)
T = pd.DataFrame(rows); print(T.to_string(index=False))
open(f'{D}/speed_map_bytype.md', 'w').write(f'# 前線の動き方で分けた地域ごとの速度・停滞(3時間の移動、{NEV}事例)\n\n'
    + f'3時間の区切り: {S.type.value_counts().to_dict()}(adv = 前進、stall = 停滞、ret = 後退)\n\n'
    + '速さは事例ごとの中央値の中央値(km/h)。時間は、その地域を線が通った3時間の区切りの数 × 3(重なりあり)。\n\n'
    + '| ' + ' | '.join(T.columns) + ' |\n|' + '---|' * len(T.columns) + '\n'
    + ''.join('| ' + ' | '.join(str(v) for v in r) + ' |\n' for r in T.itertuples(index=False)))

meta = json.load(open(f'{VW}/events.json')); img = plt.imread(f'{VW}/map.jpg'); Z = 2 ** meta['zoom']
px = lambda lon: ((lon + 180) / 360 * Z - meta['tx0']) * 256
py = lambda lat: ((1 - np.log(np.tan(np.radians(lat)) + 1 / np.cos(np.radians(lat))) / math.pi) / 2 * Z - meta['ty0']) * 256
x0, x1 = px(C.clon.min() - 0.15), px(C.clon.max() + 0.15); y0, y1 = py(C.clat.max() + 0.12), py(C.clat.min() - 0.12)
nev = S.reset_index().groupby('type').event.nunique()
fig, axs = plt.subplots(1, 3, figsize=(18, 7.6))
spec = [('adv', f'Advancing (warm -> cold side), {nev["adv"]} events\nspeed, km/h (median)', 'Reds', 0, 8),
        ('stall', f'Stalled (|v| < 2 km/h), {nev["stall"]} events\nnumber of events stalled here', 'Purples', 0, None),
        ('ret', f'Retreating (cold -> warm side), {nev["ret"]} events\nspeed, km/h (median)', 'Blues', 0, 8)]
for ax, (ty, ttl, cm, lo, hi) in zip(axs, spec):
    c = C[C.type == ty]; hi = hi or float(c.value.max())
    ax.imshow(img, extent=(0, img.shape[1], img.shape[0], 0), alpha=0.5)
    cmap = plt.get_cmap(cm); norm = plt.Normalize(lo, hi)
    for r in c.itertuples():
        xa, xb = px(r.clon - 0.025), px(r.clon + 0.025); ya, yb = py(r.clat + 0.025), py(r.clat - 0.025)
        ax.add_patch(plt.Rectangle((xa, ya), xb - xa, yb - ya, color=cmap(norm(r.value)), alpha=0.85, lw=0))
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(ttl, fontsize=11)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.7)
fig.suptitle(f'Local front behavior by type, {NEV} clear events (hourly AMeDAS, 3-h steps; speed maps: cells with >= 5 events)', fontsize=13)
fig.tight_layout(); fig.savefig(f'{Fg}/3_speed/speed_map_bytype.png', dpi=110)

if DEM:   # 背景を標高にした同じ3枚
    from kanto_dem import load_dem, draw_relief
    E_, sea_, px, py = load_dem(VW, DEM)
    fig, axs = plt.subplots(1, 3, figsize=(18, 7.6))
    for ax, (ty, ttl, cm, lo, hi) in zip(axs, spec):
        c = C[C.type == ty]; hi = hi or float(c.value.max())
        draw_relief(ax, E_, sea_)
        cmap = plt.get_cmap(cm); norm = plt.Normalize(lo, hi)
        for r in c.itertuples():
            if ty == 'stall' and r.value < 10: continue          # 停滞は10事例以上のセルだけ(地形が見えるように)
            xa, xb = px(r.clon - 0.025), px(r.clon + 0.025); ya, yb = py(r.clat + 0.025), py(r.clat - 0.025)
            ax.add_patch(plt.Rectangle((xa, ya), xb - xa, yb - ya, color=cmap(norm(r.value)), alpha=0.7, lw=0))
        ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(ttl + ('  (cells >= 10 events)' if ty == 'stall' else ''), fontsize=11)
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.7)
    fig.suptitle(f'Front behavior by type over elevation (gray shading; contours 50 / 100 / 200 m), {NEV} clear events, 3-h steps', fontsize=13)
    fig.tight_layout(); fig.savefig(f'{Fg}/3_speed/speed_map_bytype_relief.png', dpi=110)
