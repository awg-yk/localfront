"""11〜3月の格子法(kanto_nm_run.py の候補ライン)で、しきい値 54通り(温度傾度3 × 長さ3 × 風の差3 × 継続時間2)を比べる。
目的: しきい値を変えても、前線の通る範囲・季節・時刻などの結論が変わらないかを確かめる。Fujibe (1992) と比べられる量も出す。

各条件での手順
  前線のある時刻 = 条件を満たすラインが1本以上ある時刻。事例 = その時刻が続く区間(1時間の途切れは可)で、継続時間が3時間以上(または6時間以上)。
  事例の範囲 = 事例の間に、条件を満たすラインが通ったセル(0.05°)の集まり。
比べる量
  - 1冬あたりの事例数、月別(11〜3月)の割合、開始時刻(4時間帯)の割合、継続時間の分布(Fujibe 1992 表1と同じ区切り)
  - 前線ラインの平均緯度が北緯35.8°より南にある時間の割合(Fujibe 1992 が平野の南北の区切りに使った緯度)
  - 事例ごとの最も北の位置: 1時間ごとに前線ラインの平均緯度(長さで重み付け)を求め、事例の中での最大値をとる(中央値、90%値)。
    ラインの1点の最北にすると、平野の北端や茨城沿岸の別のラインに引っ張られ、どの条件でも格子の北端(36.7°)になるため
  - 事例数の地図: 既定の条件(上位5%・50 km・2 m/s・6時間。2026-12-21 に3時間から変更)の地図との相関、最多のセルの位置、最多の半分以上のセルの範囲の重なり(Jaccard)
使い方: python3 kanto_nm_compare.py <data> <figures> <タイルのキャッシュ> <stations.csv>
"""
import sys, itertools
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from kanto_grid_cells import event_spans
from kanto_grid_cells_count import NX, NY, CLAT, CLON

D, F, CACHE, STN = sys.argv[1:5]
R = np.load(f'{D}/nm_runs.npz'); THRS = R['thrs']
runs = pd.DataFrame({k: R[k] for k in ('t', 'k', 'len', 'G', 'dv', 'de', 'lat', 'lon', 'ncell')})
runs['t'] = pd.to_datetime(runs.t); off = np.r_[0, np.cumsum(R['ncell'])]; CELLS = R['cells']
IDX = pd.date_range('2009-11-01 01:00', '2025-04-01 00:00', freq='h')
INW = IDX.month.isin([11, 12, 1, 2, 3]); NWIN = 16
PCT = ['10%', '5%', '3%']; LS = (30, 50, 80); DVS = (1, 2, 3); DURS = (3, 6)
BASE = (1, 50, 2, 6)   # 既定(2026-12-21 に3時間から6時間へ。明瞭な前線の条件に統一)
MON = [11, 12, 1, 2, 3]; MLAB = ['Nov', 'Dec', 'Jan', 'Feb', 'Mar']
DBINS = [(3, 6), (7, 9), (10, 12), (13, 18), (19, 10**4)]; DLAB = ['<=6', '7-9', '10-12', '13-18', '>18']
FUJIBE = np.array([58, 69, 36, 23, 4])     # Fujibe (1992) 表1、中規模温暖前線190事例(≦6時間に3〜6時間以外も含む)
CELL_LAT = np.repeat(CLAT, NX)


def combo(k, L, dv, dur):
    r = runs[(runs.k == k) & (runs.len >= L) & ((runs.dv >= dv) | (runs.de >= dv))]   # 風の差: 南風成分か東風成分(2026-12-21 から)
    front = pd.Series(IDX.isin(r.t.unique()) & INW, index=IDX)
    spans = event_spans(front, dur, 1)
    by_t = r.groupby('t').indices; rows = r.index.values
    ev = np.zeros(NY * NX, int); evs = []
    for a, b in spans:
        sel = [rows[i] for tt in pd.date_range(a, b, freq='h') for i in by_t.get(tt, [])]
        c = np.unique(np.concatenate([CELLS[off[i]:off[i + 1]] for i in sel])) if sel else np.array([], int)
        ev[c] += 1
        sub = runs.loc[sel]
        south = np.average(sub.lat < 35.8, weights=sub.len) if len(sub) else np.nan
        north = sub.assign(w=sub.lat * sub.len).groupby('t')[['w', 'len']].sum().pipe(lambda x: (x.w / x.len).max()) if len(sub) else np.nan
        evs.append(dict(start=a, end=b, dur=int((b - a) / pd.Timedelta('1h')) + 1, north=north,
                        south_share=south, month=a.month, band=a.hour // 6))
    E = pd.DataFrame(evs)
    return E, ev.reshape(NY, NX)


res = {}; maps = {}
for k, L, dv, dur in itertools.product(range(3), LS, DVS, DURS):
    E, m = combo(k, L, dv, dur); res[(k, L, dv, dur)] = E; maps[(k, L, dv, dur)] = m
    print(PCT[k], L, dv, dur, len(E), flush=True)

B = maps[BASE]; bmask = B > 0


def top_area(m): return m >= 0.5 * m.max()


rows = []
for key, E in res.items():
    m = maps[key]; k, L, dv, dur = key
    both = (m > 0) | bmask
    iy, ix = np.unravel_index(m.argmax(), m.shape)
    ta, tb = top_area(m), top_area(B)
    row = dict(pct=PCT[k], L=L, dv=dv, dur=dur, events_per_winter=len(E) / NWIN,
               corr_with_base=np.corrcoef(m[both], B[both])[0, 1], max_lat=CLAT[iy], max_lon=CLON[ix], max_events=m.max(),
               top_jaccard=(ta & tb).sum() / (ta | tb).sum(), south_of_35_8=E.south_share.mean() * 100,
               north_median=E.north.median(), north_p90=E.north.quantile(.9))
    for mo, lab in zip(MON, MLAB): row[lab] = (E.month == mo).mean() * 100
    for b, lab in enumerate(['00-05', '06-11', '12-17', '18-23']): row[lab] = (E.band == b).mean() * 100
    for (lo, hi), lab in zip(DBINS, DLAB): row['d' + lab] = ((E.dur >= lo) & (E.dur <= hi)).mean() * 100
    rows.append(row)
T = pd.DataFrame(rows); T.round(2).to_csv(f'{D}/nm_compare.csv', index=False)
np.savez_compressed(f'{D}/nm_maps.npz', keys=np.array([list(map(str, k)) for k in maps]), maps=np.stack(list(maps.values())), lat=CLAT, lon=CLON)
res[BASE].assign(start=lambda x: x.start.dt.strftime('%Y-%m-%d %H'), end=lambda x: x.end.dt.strftime('%Y-%m-%d %H')).round(3).to_csv(
    f'{D}/nm_events_base.csv', index=False)

# ---- まとめの表(md)
def rng(c): return f'{T[c].min():.1f}〜{T[c].max():.1f}'
b = T[(T.pct == '5%') & (T.L == 50) & (T.dv == 2) & (T.dur == 6)].iloc[0]
L_ = ['# 11〜3月の格子法: しきい値54通りの比較(2009/10〜2024/25 の16冬)', '',
      f'温度傾度のしきい値(11〜3月の上位10・5・3%): {THRS[0]}・{THRS[1]}・{THRS[2]} ℃/100 km。既定 = 上位5%・50 km・2 m/s・6時間。', '',
      '| 量 | 既定 | 54通りの範囲 | 継続3時間の27通り | 継続6時間の27通り |', '|---|---|---|---|---|']
for c, lab in [('events_per_winter', '1冬あたりの事例数'), ('corr_with_base', '地図の相関(既定と)'), ('top_jaccard', '最多の半分以上の範囲の重なり'),
               ('south_of_35_8', '35.8°Nより南の時間(%)'), ('north_median', '最も北の平均位置(中央値、°N)'), ('north_p90', '最も北の平均位置(90%値、°N)'),
               ('Nov', '11月(%)'), ('Dec', '12月(%)'), ('Jan', '1月(%)'), ('Feb', '2月(%)'), ('Mar', '3月(%)'),
               ('00-05', '開始0〜5時(%)'), ('06-11', '開始6〜11時(%)'), ('12-17', '開始12〜17時(%)'), ('18-23', '開始18〜23時(%)')]:
    t3, t6 = T[T.dur == 3], T[T.dur == 6]
    L_.append(f'| {lab} | {b[c]:.2f} | {rng(c)} | {t3[c].min():.2f}〜{t3[c].max():.2f} | {t6[c].min():.2f}〜{t6[c].max():.2f} |')
mx = T.groupby(['max_lat', 'max_lon']).size().sort_values(ascending=False)
L_ += ['', '最多のセルの位置(54通りの内訳): ' + '、'.join(f'{la:.2f}N {lo:.2f}E: {n}通り' for (la, lo), n in mx.items()), '',
       '## 継続時間の分布(既定の条件、継続6時間以上)と Fujibe (1992) 表1', '',
       '| 継続時間 | ' + ' | '.join(DLAB) + ' |', '|---|' + '---|' * 5,
       '| 今回(%) | ' + ' | '.join(f'{b["d" + l]:.0f}' for l in DLAB) + ' |',
       '| Fujibe 1992(%、190事例) | ' + ' | '.join(f'{v / FUJIBE.sum() * 100:.0f}' for v in FUJIBE) + ' |', '',
       '## 54通りの全体', '', T.round(2).to_string(index=False)]
open(f'{D}/nm_compare.md', 'w').write('\n'.join(L_)); print('\n'.join(L_[:30]))

# ---- 図1: 既定の条件の地図(3時間・6時間)、地理院地図に重ねる
from PIL import Image
import kanto_grid_cells_gsi as G
from kanto_common import load_stations
S = load_stations(STN)
x0, y1 = G.tile_xy(G.LON0, G.LAT0); x1, y0 = G.tile_xy(G.LON1, G.LAT1)
tx0, tx1, ty0, ty1 = int(x0), int(x1), int(y0), int(y1)
img = Image.new('RGB', ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256))
for tx in range(tx0, tx1 + 1):
    for ty in range(ty0, ty1 + 1): img.paste(G.get_tile(G.Z, tx, ty, CACHE), ((tx - tx0) * 256, (ty - ty0) * 256))
ext = (tx0, tx1 + 1, ty1 + 1, ty0)
ex, _ = G.merc(np.r_[CLON - 0.025, CLON[-1] + 0.025], CLAT[0]); _, ey = G.merc(CLON[0], np.r_[CLAT - 0.025, CLAT[-1] + 0.025])
sx, sy = G.merc([v[1] for v in S.values()], [v[0] for v in S.values()])


def draw(ax, a, vmax, title, small=False):
    ax.imshow(img, extent=ext, interpolation='bilinear')
    m = ax.pcolormesh(ex, ey, np.ma.masked_where(a <= 0, a), cmap='plasma', alpha=0.6, shading='flat', vmin=0, vmax=vmax)
    if not small: ax.scatter(sx, sy, s=4, c='k', zorder=3)
    yl = G.merc(139, 35.8)[1]; ax.axhline(yl, color='k', lw=.6, ls=':')
    ax.set_xlim(G.merc(G.LON0, G.LAT0)[0], G.merc(G.LON1, G.LAT0)[0]); ax.set_ylim(G.merc(G.LON0, G.LAT0)[1], G.merc(G.LON0, G.LAT1)[1])
    if small: ax.set_xticks([]); ax.set_yticks([])
    else:
        lt = np.arange(35, 37.1, 0.5); ln = np.arange(139, 141.1, 0.5)
        ax.set_xticks(G.merc(ln, 36)[0]); ax.set_xticklabels([f'{v:.1f}E' for v in ln], fontsize=7)
        ax.set_yticks(G.merc(139, lt)[1]); ax.set_yticklabels([f'{v:.1f}N' for v in lt], fontsize=7)
    ax.set_title(title, fontsize=8 if small else 10); return m


fig, axs = plt.subplots(1, 2, figsize=(13, 7.5))
for ax, dur in zip(axs, DURS):
    key = (1, 50, 2, dur); m = maps[key]
    mm = draw(ax, m, m.max(), f'duration >= {dur} h: {len(res[key])} events ({len(res[key]) / NWIN:.1f}/winter), max {m.max()}')
    plt.colorbar(mm, ax=ax, shrink=0.7, label='events per cell (16 winters)')
fig.suptitle(f'Fronts per 0.05-deg cell, Nov-Mar 2009/10-2024/25 (|grad T| top 5% = {THRS[1]}, length >= 50 km, wind diff >= 2 m/s). '
             'Dotted: 35.8N. Base map: GSI Tiles', fontsize=9)
fig.tight_layout(); fig.savefig(f'{F}/2_frequency/nm_maps_base.png', dpi=85); plt.close(fig)

# ---- 図2: 27通り(継続3時間)の地図。最大値で割ってそろえる
for dur in DURS:
    fig, axs = plt.subplots(3, 9, figsize=(27, 11))
    for (k, L, dv), ax in zip(itertools.product(range(3), LS, DVS), axs.ravel()):
        m = maps[(k, L, dv, dur)]; r = T[(T.pct == PCT[k]) & (T.L == L) & (T.dv == dv) & (T.dur == dur)].iloc[0]
        draw(ax, m / max(m.max(), 1), 1, f'{PCT[k]} {L}km {dv}m/s: {len(res[(k, L, dv, dur)])} ev, r={r.corr_with_base:.2f}', small=True)
    fig.suptitle(f'Events per cell divided by the maximum, 27 threshold combinations, duration >= {dur} h, Nov-Mar 2009/10-2024/25. '
                 'r = correlation with the default map (5%, 50 km, 2 m/s, 3 h)', fontsize=12)
    fig.tight_layout(); fig.savefig(f'{F}/2_frequency/nm_maps_27_dur{dur}.png', dpi=60); plt.close(fig)

# ---- 図3: 量の比較(54通り)
fig, axs = plt.subplots(2, 3, figsize=(18, 9.5))
x = np.arange(len(T)); col = np.where(T.dur == 3, '#1b9e77', '#d95f02')
lab = [f'{p} {l} {d}' for p, l, d in zip(T.pct, T.L, T.dv)]
ax = axs[0, 0]; ax.scatter(T.events_per_winter, T.corr_with_base, c=col)
ax.set_xlabel('events per winter'); ax.set_ylabel('map correlation with default'); ax.set_title('Map similarity'); ax.grid(alpha=.3)
ax.scatter([], [], c='#1b9e77', label='>= 3 h'); ax.scatter([], [], c='#d95f02', label='>= 6 h'); ax.legend()
for ax, cols, ttl in ((axs[0, 1], MLAB, 'Month of event start (%)'), (axs[0, 2], ['00-05', '06-11', '12-17', '18-23'], 'Start time JST (%)'),
                      (axs[1, 0], ['d' + l for l in DLAB], 'Duration (h, %)')):
    for d, c in zip(DURS, ('#1b9e77', '#d95f02')):
        sub = T[T.dur == d]
        ax.boxplot([sub[cc] for cc in cols], positions=np.arange(len(cols)) + (-.18 if d == 3 else .18), widths=.3,
                   patch_artist=True, boxprops=dict(facecolor=c, alpha=.5), medianprops=dict(color='k'))
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([c.lstrip('d') for c in cols]); ax.set_title(ttl); ax.grid(alpha=.3)
axs[1, 0].plot(range(5), FUJIBE / FUJIBE.sum() * 100, 'k^--', label='Fujibe (1992), 190 MWFs'); axs[1, 0].legend()
ax = axs[1, 1]
for d, c in zip(DURS, ('#1b9e77', '#d95f02')):
    sub = T[T.dur == d]; ax.scatter(sub.events_per_winter, sub.south_of_35_8, c=c)
ax.set_xlabel('events per winter'); ax.set_ylabel('front hours south of 35.8N (%)'); ax.set_title('North-south position'); ax.grid(alpha=.3)
ax = axs[1, 2]
for d, c in zip(DURS, ('#1b9e77', '#d95f02')):
    sub = T[T.dur == d]; ax.errorbar(sub.events_per_winter, sub.north_median, yerr=[sub.north_median * 0, sub.north_p90 - sub.north_median], fmt='o', c=c, alpha=.7)
ax.axhline(35.8, color='k', ls=':'); ax.set_xlabel('events per winter'); ax.set_ylabel('northernmost hourly mean front latitude (median, bar to 90%)')
ax.set_title('Inland reach per event'); ax.grid(alpha=.3)
fig.suptitle('54 threshold combinations (|grad T| top 10/5/3%, length 30/50/80 km, wind diff 1/2/3 m/s, duration 3/6 h), Nov-Mar 2009/10-2024/25', fontsize=11)
fig.tight_layout(); fig.savefig(f'{F}/2_frequency/nm_robustness.png', dpi=85); plt.close(fig)
print('図を保存')
