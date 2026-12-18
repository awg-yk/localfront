"""先生の助言③: 風の差(暖かい側 − 冷たい側の南風成分 ≥ 2 m/s)の条件を外すと、事例と分布がどう変わるか。

kanto_nm_run.py の候補ライン(nm_runs.npz、風の差は条件にせず記録だけしてある)を使い、検出をやり直さずに条件だけを変える。
比べる条件(温度傾度・長さ・継続時間は今のまま):
  - 今の条件: 風の差 ≥ 2 m/s
  - 向きだけ: 風の差 ≥ 0 m/s(暖かい側の方が南風寄りなら可)
  - 風の条件なし
事例の組: 多い場所・月・時刻に使う組(上位5%・50 km・3時間以上)と、明瞭な前線の組(上位3%・50 km・6時間以上)。
出す量: 1冬あたりの事例数、増えた事例、目視の答え合わせ(2023/24冬)、月・開始時刻、格子ごとの事例数の地図と増えた分の地図、
        風の差の分布(ラインの時間)。
出力: <data>/nodv_summary.md、nodv_events.csv(風の条件なしの事例。今の条件でも事例になるかの印つき)、<figures>/4_compare/nodv_maps.png
使い方: python3 kanto_nodv.py <data> <figures> <viewer> <標高タイルのフォルダ>
"""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from kanto_grid_cells import event_spans
from kanto_grid_cells_count import NX, NY, CLAT, CLON
from kanto_dem import load_dem, draw_relief

D, Fg, VW, DEM = sys.argv[1:5]
R = np.load(f'{D}/nm_runs.npz'); THRS = R['thrs']
runs = pd.DataFrame({k: R[k] for k in ('t', 'k', 'len', 'G', 'dv', 'lat', 'lon', 'ncell')})
runs['t'] = pd.to_datetime(runs.t); off = np.r_[0, np.cumsum(R['ncell'])]; CELLS = R['cells']
IDX = pd.date_range('2009-11-01 01:00', '2025-04-01 00:00', freq='h'); INW = IDX.month.isin([11, 12, 1, 2, 3]); NWIN = 16
CONDS = [('now', '今の条件(風の差 ≥ 2 m/s)', 2.0), ('dir', '向きだけ(風の差 ≥ 0 m/s)', 0.0), ('none', '風の条件なし', -np.inf)]
SETS = [('base', '多い場所・月・時刻の組(上位5%・50 km・3時間以上)', 1, 3), ('clear', '明瞭な前線の組(上位3%・50 km・6時間以上)', 2, 6)]
LAB = pd.read_csv(f'{D}/front_event_labels.csv'); LAB['d'] = pd.to_datetime(LAB.date, errors='coerce').dt.date


def detect(k, dur, dvmin):
    """条件を満たすラインのある時刻を事例にまとめ、事例ごとの通ったセルを数える"""
    r = runs[(runs.k == k) & (runs.len >= 50) & (runs.dv >= dvmin)]
    spans = event_spans(pd.Series(IDX.isin(r.t.unique()) & INW, index=IDX), dur, 1)
    by_t = r.groupby('t').indices; rows = r.index.values; m = np.zeros(NY * NX, int); ev = []
    for a, b in spans:
        sel = [rows[i] for tt in pd.date_range(a, b, freq='h') for i in by_t.get(tt, [])]
        c = np.unique(np.concatenate([CELLS[off[i]:off[i + 1]] for i in sel])); m[c] += 1
        sub = runs.loc[sel]
        ev.append(dict(start=a, end=b, dur=int((b - a) / pd.Timedelta('1h')) + 1, month=a.month, band=a.hour // 6,
                       dv_median=round(float(sub.dv.median()), 2), lat=round(float(np.average(sub.lat, weights=sub.len)), 3),
                       lon=round(float(np.average(sub.lon, weights=sub.len)), 3)))
    return pd.DataFrame(ev), m.reshape(NY, NX)


def label_check(E):
    w = E[(E.start >= '2023-11-01') & (E.start < '2024-04-01')]
    days = {d.date() for a, b in zip(w.start, w.end) for d in pd.date_range(a.normalize(), b.normalize())}
    f = LAB[LAB.label == 'front'].d.dropna(); n = LAB[LAB.label == 'not_front'].d.dropna()
    return sum(d in days for d in f), len(f), sum(d in days for d in n), len(n), [str(d) for d in n if d in days]


def overlaps(E, F):
    """E の各事例が、F のどれかの事例と時間が重なるか"""
    return np.array([((F.start <= b) & (F.end >= a)).any() for a, b in zip(E.start, E.end)])


res = {}
for sk, _, k, dur in SETS:
    for ck, _, dvmin in CONDS:
        res[(sk, ck)] = detect(k, dur, dvmin); print(sk, ck, len(res[(sk, ck)][0]), flush=True)

L = ['# 風の差の条件を外したときの変化(先生の助言③)', '',
     f'16冬(2009/10〜2024/25)の11〜3月、60地点。温度傾度のしきい値: 上位5% = {THRS[1]}、上位3% = {THRS[2]} ℃/100 km。長さ50 km以上。', '']
# ---- ラインの時間で見た風の差の分布
for sk, sname, k, dur in SETS:
    r = runs[(runs.k == k) & (runs.len >= 50) & INW[np.searchsorted(IDX, runs.t)].astype(bool)] if False else runs[(runs.k == k) & (runs.len >= 50) & runs.t.dt.month.isin([11, 12, 1, 2, 3])]
    hrs = r.groupby('t').dv.max()
    L += [f'## {sname}', '',
          f'ラインのある時刻(どれか1本でも): {len(hrs)}時間。そのうち、一番風の差が大きい線で見て '
          f'2 m/s以上 {(hrs >= 2).mean() * 100:.0f}%、0〜2 m/s {((hrs >= 0) & (hrs < 2)).mean() * 100:.0f}%、0 m/s未満(暖かい側の方が北風寄り) {(hrs < 0).mean() * 100:.0f}%。', '',
          '| 条件 | 事例数 | 1冬あたり | 継続時間の中央値 | 目視: 前線の日を検出 | 目視: 前線でない日を誤検出 | 今の条件の事例と重ならない事例 |', '|---|---|---|---|---|---|---|']
    En, _ = res[(sk, 'now')]
    for ck, cname, _ in CONDS:
        E, m = res[(sk, ck)]; a, na, b, nb, bad = label_check(E); new = (~overlaps(E, En)).sum() if ck != 'now' else 0
        L.append(f'| {cname} | {len(E)} | {len(E) / NWIN:.1f} | {E.dur.median():.0f} h | {a}/{na} | {b}/{nb}' + (f'({", ".join(bad)})' if bad else '') + f' | {new} |')
    L += ['', '月別(%)と開始時刻(%)', '', '| 条件 | 11月 | 12月 | 1月 | 2月 | 3月 | 0〜5時 | 6〜11時 | 12〜17時 | 18〜23時 |', '|---|' + '---|' * 9]
    for ck, cname, _ in CONDS:
        E = res[(sk, ck)][0]
        L.append(f'| {cname} | ' + ' | '.join(f'{(E.month == mo).mean() * 100:.0f}' for mo in (11, 12, 1, 2, 3)) + ' | '
                 + ' | '.join(f'{(E.band == b).mean() * 100:.0f}' for b in range(4)) + ' |')
    mn, mx = res[(sk, 'now')][1], res[(sk, 'none')][1]; both = (mn > 0) | (mx > 0)
    iy, ix = np.unravel_index(mx.argmax(), mx.shape); jy, jx = np.unravel_index((mx - mn).argmax(), mx.shape)
    L += ['', f'地図: 今の条件との相関 {np.corrcoef(mn[both], mx[both])[0, 1]:.2f}(風の条件なし)。最多のセル: 今 {CLAT[np.unravel_index(mn.argmax(), mn.shape)[0]]:.2f}N '
          f'{CLON[np.unravel_index(mn.argmax(), mn.shape)[1]]:.2f}E({mn.max()})、条件なし {CLAT[iy]:.2f}N {CLON[ix]:.2f}E({mx.max()})。'
          f'一番増えたセル: {CLAT[jy]:.2f}N {CLON[jx]:.2f}E(+{(mx - mn).max()})。', '']
    if sk == 'base':
        E = res[(sk, 'none')][0].copy(); E['in_now'] = overlaps(E, res[(sk, 'now')][0])
        E.assign(start=E.start.dt.strftime('%Y-%m-%d %H'), end=E.end.dt.strftime('%Y-%m-%d %H')).to_csv(f'{D}/nodv_events.csv', index=False)
        x = E[~E.in_now]
        L += [f'今の条件の事例と重ならない(風の条件を外して初めて出る)事例 {len(x)} のようす: 線の風の差の中央値 {x.dv_median.median():.1f} m/s'
              f'(今の条件でも出る事例は {E[E.in_now].dv_median.median():.1f} m/s)、平均の位置 {x.lat.median():.2f}N {x.lon.median():.2f}E'
              f'(今の条件でも出る事例は {E[E.in_now].lat.median():.2f}N {E[E.in_now].lon.median():.2f}E)、継続時間の中央値 {x.dur.median():.0f} h。', '']
open(f'{D}/nodv_summary.md', 'w').write('\n'.join(L)); print('\n'.join(L))

# ---- 地図: 2組 × (今の条件、風の条件なし、増えた分)
E_, sea_, px, py = load_dem(VW, DEM)
x0, x1 = px(CLON.min() - 0.05), px(CLON.max() + 0.05); y0, y1 = py(CLAT.max() + 0.05), py(CLAT.min() - 0.05)
fig, axs = plt.subplots(2, 3, figsize=(18, 14))
for row, (sk, sname, k, dur) in zip(axs, SETS):
    mn, mx = res[(sk, 'now')][1], res[(sk, 'none')][1]; nn, nx_ = len(res[(sk, 'now')][0]), len(res[(sk, 'none')][0])
    vmax = mx.max()
    for ax, (arr, ttl, cm, hi) in zip(row, [(mn, f'wind diff >= 2 m/s (now): {nn} events', 'viridis', vmax),
                                            (mx, f'no wind condition: {nx_} events', 'viridis', vmax),
                                            (mx - mn, 'added by removing the wind condition', 'Reds', max((mx - mn).max(), 1))]):
        draw_relief(ax, E_, sea_); cmap = plt.get_cmap(cm); norm = plt.Normalize(0, hi)
        for iy in range(NY):
            for ix in range(NX):
                v = arr[iy, ix]
                if v <= 0: continue
                xa, xb = px(CLON[ix] - 0.025), px(CLON[ix] + 0.025); ya, yb = py(CLAT[iy] + 0.025), py(CLAT[iy] - 0.025)
                ax.add_patch(plt.Rectangle((xa, ya), xb - xa, yb - ya, color=cmap(norm(v)), alpha=0.75, lw=0))
        ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(ttl, fontsize=12)
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.75, label='events per 0.05-deg cell')
    row[0].text(-0.04, 0.5, 'top 5%, >= 3 h' if sk == 'base' else 'top 3%, >= 6 h (clear)', transform=row[0].transAxes,
                rotation=90, va='center', ha='right', fontsize=14, fontweight='bold')
fig.suptitle('Effect of removing the wind condition (south-wind difference warm - cold >= 2 m/s), Nov-Mar 2009/10-2024/25, 60 stations', fontsize=14)
fig.tight_layout(); fig.savefig(f'{Fg}/4_compare/nodv_maps.png', dpi=100)
