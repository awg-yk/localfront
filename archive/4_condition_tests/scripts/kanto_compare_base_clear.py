"""統計用の527事例(上位5%・3時間以上)と、明瞭な前線の145事例(上位3%・6時間以上)で、
多い場所・月・時刻を比べる。145事例に統一してよいかを決めるための比較(2026-12-21)。

どちらも 長さ50 km以上・風の差(暖かい側の南風成分か東風成分が2 m/s以上強い)・1時間の途切れは可。
11〜3月: nm_runs.npz の候補ラインから、kanto_nm_compare.py と同じ手順で事例と事例の範囲(0.05°セル)を作る。
4〜10月: kanto_nm_run_other.py の nm_events_other.csv(527事例と同じ条件)と nm_events_other_clear.csv(145事例と同じ条件)。
出力: data/compare_base_clear.md、figures/2_frequency/compare_base_clear.png
使い方: python3 kanto_compare_base_clear.py <data> <figures> <タイルのキャッシュ> <stations.csv>
"""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from kanto_grid_cells import event_spans
from kanto_grid_cells_count import NX, NY, CLAT, CLON

D, F, CACHE, STN = sys.argv[1:5]
R = np.load(f'{D}/nm_runs.npz'); THRS = R['thrs']
runs = pd.DataFrame({k: R[k] for k in ('t', 'k', 'len', 'dv', 'de', 'lat')})
runs['t'] = pd.to_datetime(runs.t); off = np.r_[0, np.cumsum(R['ncell'])]; CELLS = R['cells']
IDX = pd.date_range('2009-11-01 01:00', '2025-04-01 00:00', freq='h'); INW = IDX.month.isin([11, 12, 1, 2, 3]); NWIN = 16
SETS = {'527': (1, 3), '145': (2, 6)}      # (温度傾度のしきい値の番号 0/1/2 = 上位10/5/3%, 継続時間)


def events(k, dur):
    """事例(開始・終了・継続・北緯35.8°より南の割合)と、事例ごとに線が通ったセルの数え上げ"""
    r = runs[(runs.k == k) & (runs.len >= 50) & ((runs.dv >= 2) | (runs.de >= 2))]
    front = pd.Series(IDX.isin(r.t.unique()) & INW, index=IDX)
    by_t = r.groupby('t').indices; rows = r.index.values
    ev = np.zeros(NY * NX, int); out = []
    for a, b in event_spans(front, dur, 1):
        sel = [rows[i] for tt in pd.date_range(a, b, freq='h') for i in by_t.get(tt, [])]
        if sel: ev[np.unique(np.concatenate([CELLS[off[i]:off[i + 1]] for i in sel]))] += 1
        sub = runs.loc[sel]
        out.append(dict(start=a, end=b, dur=int((b - a) / pd.Timedelta('1h')) + 1,
                        south=np.average(sub.lat < 35.8, weights=sub.len) if len(sub) else np.nan))
    return pd.DataFrame(out), ev.reshape(NY, NX)


E, M = {}, {}
for name, (k, dur) in SETS.items():
    E[name], M[name] = events(k, dur)
O = {'527': pd.read_csv(f'{D}/nm_events_other.csv', parse_dates=['start']),
     '145': pd.read_csv(f'{D}/nm_events_other_clear.csv', parse_dates=['start'])}
MONTHS = list(range(1, 13)); BANDS = ['0〜5時', '6〜11時', '12〜17時', '18〜23時']
per_year = {n: np.array([((E[n].start.dt.month == m).sum() if m in (11, 12, 1, 2, 3) else (O[n].start.dt.month == m).sum()) / 16
                         for m in MONTHS]) for n in SETS}
band = {n: np.bincount(E[n].start.dt.hour // 6, minlength=4) / len(E[n]) * 100 for n in SETS}
band_o = {n: np.bincount(O[n].start.dt.hour // 6, minlength=4) / max(len(O[n]), 1) * 100 for n in SETS}
a, b = M['527'].ravel(), M['145'].ravel(); use = (a > 0) | (b > 0)
corr = np.corrcoef(a[use], b[use])[0, 1]
top = lambda m: m >= 0.5 * m.max()
jac = (top(M['527']) & top(M['145'])).sum() / (top(M['527']) | top(M['145'])).sum()
pk = {n: (CLAT[np.unravel_index(M[n].argmax(), M[n].shape)[0]], CLON[np.unravel_index(M[n].argmax(), M[n].shape)[1]]) for n in SETS}

L = ['# 527事例(上位5%・3時間以上)と145事例(上位3%・6時間以上)の比較', '',
     '共通: 長さ50 km以上、風の差(南風成分か東風成分)2 m/s以上、16冬の11〜3月(4〜10月は2010〜2025年の16年)。', '',
     '| 量 | 527事例 | 145事例 |', '|---|---|---|',
     f'| 11〜3月の事例数(1冬あたり) | {len(E["527"])}({len(E["527"]) / NWIN:.1f}) | {len(E["145"])}({len(E["145"]) / NWIN:.1f}) |',
     f'| 4〜10月の事例数(1年あたり) | {len(O["527"])}({len(O["527"]) / 16:.1f}) | {len(O["145"])}({len(O["145"]) / 16:.1f}) |',
     f'| 継続時間の中央値 | {E["527"].dur.median():.0f} 時間 | {E["145"].dur.median():.0f} 時間 |',
     f'| 線が北緯35.8°より南にある割合(長さの重み、事例の中央値) | {E["527"].south.median() * 100:.0f}% | {E["145"].south.median() * 100:.0f}% |',
     f'| 最多のセル | {pk["527"][0]:.2f}N {pk["527"][1]:.2f}E({M["527"].max()}事例) | {pk["145"][0]:.2f}N {pk["145"][1]:.2f}E({M["145"].max()}事例) |',
     f'| 地図の相関(セルごとの事例数) | {corr:.2f} | |',
     f'| 最多の半分以上の範囲の重なり(Jaccard) | {jac:.2f} | |', '',
     '## 月別(1年あたりの事例数、11〜3月は16冬、4〜10月は16年)', '',
     '| 月 | ' + ' | '.join(map(str, MONTHS)) + ' |', '|' + '---|' * 13]
for n in SETS:
    L.append(f'| {n}事例の条件 | ' + ' | '.join(f'{v:.1f}' for v in per_year[n]) + ' |')
L += ['', '## 11〜3月の月別の割合(%)', '', '| 月 | 11 | 12 | 1 | 2 | 3 |', '|---|---|---|---|---|---|']
for n in SETS:
    L.append(f'| {n}事例 | ' + ' | '.join(f'{(E[n].start.dt.month == m).mean() * 100:.0f}' for m in (11, 12, 1, 2, 3)) + ' |')
L += ['', '## 始まる時刻の割合(%)', '', '| | ' + ' | '.join(BANDS) + ' |', '|---|---|---|---|---|']
for n in SETS:
    L.append(f'| {n}事例(11〜3月) | ' + ' | '.join(f'{v:.0f}' for v in band[n]) + ' |')
    L.append(f'| {n}事例の条件(4〜10月) | ' + ' | '.join(f'{v:.0f}' for v in band_o[n]) + ' |')
open(f'{D}/compare_base_clear.md', 'w').write('\n'.join(L)); print('\n'.join(L))

# ---- 図: 上段 = 地図2枚、下段 = 月別(1年あたり)と始まる時刻(11〜3月)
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
COL = {'527': '#7A8899', '145': '#2E5A88'}
LAB = {'527': '527 events (top 5%, >= 3 h)', '145': '145 events (top 3%, >= 6 h)'}

fig = plt.figure(figsize=(14, 12))
gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1])
for i, n in enumerate(SETS):
    ax = fig.add_subplot(gs[0, i]); m = M[n]
    ax.imshow(img, extent=ext, interpolation='bilinear')
    mm = ax.pcolormesh(ex, ey, np.ma.masked_where(m <= 0, m), cmap='plasma', alpha=0.6, shading='flat', vmin=0, vmax=m.max())
    ax.scatter(sx, sy, s=4, c='k', zorder=3); ax.axhline(G.merc(139, 35.8)[1], color='k', lw=.6, ls=':')
    ax.set_xlim(G.merc(G.LON0, G.LAT0)[0], G.merc(G.LON1, G.LAT0)[0]); ax.set_ylim(G.merc(G.LON0, G.LAT0)[1], G.merc(G.LON0, G.LAT1)[1])
    lt = np.arange(35, 37.1, 0.5); ln = np.arange(139, 141.1, 0.5)
    ax.set_xticks(G.merc(ln, 36)[0]); ax.set_xticklabels([f'{v:.1f}E' for v in ln], fontsize=7)
    ax.set_yticks(G.merc(139, lt)[1]); ax.set_yticklabels([f'{v:.1f}N' for v in lt], fontsize=7)
    ax.set_title(f'{LAB[n]}: events per cell (max {m.max()})', fontsize=10)
    plt.colorbar(mm, ax=ax, shrink=0.75, label='events per cell (16 winters)')
ax = fig.add_subplot(gs[1, 0]); w = 0.38; x = np.arange(12)
for j, n in enumerate(SETS):
    ax.bar(x + (j - 0.5) * w, per_year[n], w * 0.92, color=COL[n], label=LAB[n])
ax.set_xticks(x); ax.set_xticklabels(MONTHS); ax.set_xlabel('month (Nov-Mar: 16 winters, Apr-Oct: 16 years)')
ax.set_ylabel('events per year'); ax.set_title('Events per month', fontsize=10); ax.legend(fontsize=8, frameon=False)
ax.spines[['top', 'right']].set_visible(False); ax.grid(axis='y', color='#e5e5e5'); ax.set_axisbelow(True)
ax = fig.add_subplot(gs[1, 1]); x = np.arange(4)
for j, n in enumerate(SETS):
    ax.bar(x + (j - 0.5) * w, band[n], w * 0.92, color=COL[n], label=LAB[n])
    for xi, v in zip(x, band[n]): ax.text(xi + (j - 0.5) * w, v + 0.8, f'{v:.0f}', ha='center', fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(['00-05', '06-11', '12-17', '18-23']); ax.set_xlabel('start time (JST), Nov-Mar')
ax.set_ylabel('% of events'); ax.set_title('Start time of events (Nov-Mar)', fontsize=10); ax.legend(fontsize=8, frameon=False)
ax.spines[['top', 'right']].set_visible(False); ax.grid(axis='y', color='#e5e5e5'); ax.set_axisbelow(True)
fig.suptitle(f'Statistics set (527) vs clear fronts (145). Both: length >= 50 km, warm side stronger by >= 2 m/s in S or E component. '
             f'Map correlation {corr:.2f}. Base map: GSI Tiles', fontsize=10)
fig.tight_layout(); fig.savefig(f'{F}/2_frequency/compare_base_clear.png', dpi=85)
