"""風の条件の比べ(先生の助言③の続き): 南風成分の差(今)と、風のベクトルで見た条件。

nm_runs_wind.npz(kanto_nm_run_wind.py)の候補ラインに条件だけを変えて当てはめ、事例をまとめ直す(温度傾度・長さ・継続時間は今のまま)。
比べる条件(量の意味は kanto_grid.py の front_runs):
  dv ≥ 2     今の条件。南風成分の差(暖かい側 − 冷たい側)
  conv ≥ x   線に直角な向きの収束。dv を線の向きによらない形にしたもの(東西向きの線では dv と同じ)
  vec ≥ x    両側の風のベクトルの差の大きさ(向きの違いでも強さの違いでもよい)
  ang ≥ x    両側の風向の違い(両側とも 0.5 m/s 以上の所だけ)
事例の組: 上位5%・50 km・3時間以上(多い場所・月・時刻)と、上位3%・50 km・6時間以上(明瞭な前線)。
出す量: 1冬あたりの事例数、目視の答え合わせ(2023/24冬: 前線11日、前線でない7日)、今の条件の事例と重ならない事例の数、今の地図との相関。
出力: <data>/wind_rule_compare.csv、wind_rule_summary.md、<figures>/4_compare/wind_rule_maps.png(今 / conv ≥ 2 / 増えた分)
使い方: python3 kanto_wind_rule.py <data> <figures> <viewer> <標高タイルのフォルダ>
"""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from kanto_grid_cells import event_spans
from kanto_grid_cells_count import NX, NY, CLAT, CLON
from kanto_dem import load_dem, draw_relief

D, Fg, VW, DEM = sys.argv[1:5]
R = np.load(f'{D}/nm_runs_wind.npz'); THRS = R['thrs']
Q = ('t', 'k', 'len', 'G', 'dv', 'lat', 'lon', 'ncell', 'conv', 'vec', 'ang', 'along')
runs = pd.DataFrame({k: R[k] for k in Q}); runs['t'] = pd.to_datetime(runs.t)
off = np.r_[0, np.cumsum(R['ncell'])]; CELLS = R['cells']
IDX = pd.date_range('2009-11-01 01:00', '2025-04-01 00:00', freq='h'); INW = IDX.month.isin([11, 12, 1, 2, 3]); NWIN = 16
LAB = pd.read_csv(f'{D}/front_event_labels.csv'); LAB['d'] = pd.to_datetime(LAB.date, errors='coerce').dt.date
FR = LAB[LAB.label == 'front'].d.dropna(); NF = LAB[LAB.label == 'not_front'].d.dropna()
RULES = [('dv>=2 (now)', lambda r: r.dv >= 2)] + \
        [(f'conv>={x}', (lambda x: lambda r: r.conv >= x)(x)) for x in (1, 1.5, 2, 3)] + \
        [(f'vec>={x}', (lambda x: lambda r: r.vec >= x)(x)) for x in (2, 3, 4)] + \
        [(f'ang>={x}', (lambda x: lambda r: r.ang >= x)(x)) for x in (45, 90)]
SETS = [('base', 1, 3), ('clear', 2, 6)]


def detect(sel):
    r = runs[sel]
    spans = event_spans(pd.Series(IDX.isin(r.t.unique()) & INW, index=IDX), DUR, 1)
    by_t = r.groupby('t').indices; rows = r.index.values; m = np.zeros(NY * NX, int)
    for a, b in spans:
        ii = [rows[i] for tt in pd.date_range(a, b, freq='h') for i in by_t.get(tt, [])]
        m[np.unique(np.concatenate([CELLS[off[i]:off[i + 1]] for i in ii]))] += 1
    E = pd.DataFrame(spans, columns=['start', 'end'])
    return E, m.reshape(NY, NX)


def days(E):
    w = E[(E.start >= '2023-11-01') & (E.start < '2024-04-01')]
    return {d.date() for a, b in zip(w.start, w.end) for d in pd.date_range(a.normalize(), b.normalize())}


rows = []; maps = {}
for sk, k, DUR in SETS:
    base = runs[(runs.k == k) & (runs.len >= 50)]
    En, mn = None, None
    for name, f in RULES:
        E, m = detect((runs.k == k) & (runs.len >= 50) & f(runs).fillna(False))
        if En is None: En, mn = E, m
        dd = days(E); both = (m > 0) | (mn > 0)
        new = sum(not ((En.start <= b) & (En.end >= a)).any() for a, b in zip(E.start, E.end))
        lost = sum(not ((E.start <= b) & (E.end >= a)).any() for a, b in zip(En.start, En.end))
        rows.append(dict(set=sk, rule=name, events=len(E), per_winter=round(len(E) / NWIN, 1),
                         front_days=f'{sum(d in dd for d in FR)}/{len(FR)}', nonfront_days=f'{sum(d in dd for d in NF)}/{len(NF)}',
                         nonfront_hit=' '.join(str(d)[5:] for d in NF if d in dd), front_missed=' '.join(str(d)[5:] for d in FR if d not in dd),
                         new_vs_now=new, lost_vs_now=lost, map_corr=round(float(np.corrcoef(m[both], mn[both])[0, 1]), 2)))
        maps[(sk, name)] = (E, m)
        print(rows[-1], flush=True)
T = pd.DataFrame(rows); T.to_csv(f'{D}/wind_rule_compare.csv', index=False)
x = runs[(runs.k == 1) & (runs.len >= 50) & runs.t.dt.month.isin([11, 12, 1, 2, 3])]
L = ['# 風の条件の比べ: 南風成分の差(今)と、風のベクトルで見た条件', '',
     f'16冬(2009/10〜2024/25)の11〜3月、60地点。温度傾度のしきい値 上位5% = {THRS[1]}、上位3% = {THRS[2]} ℃/100 km、長さ50 km以上。',
     '目視の答え合わせ: 2023/24冬の前線11日・前線でない7日(front_event_labels.csv、条件の調整には使わない)。', '',
     f'候補ライン(上位5%・50 km以上)の量の相関: dv と conv {x.dv.corr(x.conv):.2f}、dv と vec {x.dv.corr(x.vec):.2f}。'
     f'風向の違い ang が計算できた(両側とも 0.5 m/s 以上の所が半分以上)ライン {x.ang.notna().mean() * 100:.0f}%。', '']
for sk, lab in (('base', '上位5%・3時間以上'), ('clear', '上位3%・6時間以上(明瞭な前線)')):
    t = T[T.set == sk]
    L += [f'## {lab}', '', '| 条件 | 事例 | 1冬 | 前線の日 | 前線でない日 | 誤検出した日 | 見逃した日 | 今と重ならない事例 | 今の事例で消える | 地図の相関 |',
          '|---|---|---|---|---|---|---|---|---|---|']
    L += [f'| {r.rule} | {r.events} | {r.per_winter} | {r.front_days} | {r.nonfront_days} | {r.nonfront_hit} | {r.front_missed} | {r.new_vs_now} | {r.lost_vs_now} | {r.map_corr} |'
          for r in t.itertuples()] + ['']
open(f'{D}/wind_rule_summary.md', 'w').write('\n'.join(L)); print('\n'.join(L))

PICK = sys.argv[5] if len(sys.argv) > 5 else 'conv>=2'
E_, sea_, px, py = load_dem(VW, DEM)
x0, x1 = px(CLON.min() - 0.05), px(CLON.max() + 0.05); y0, y1 = py(CLAT.max() + 0.05), py(CLAT.min() - 0.05)
fig, axs = plt.subplots(2, 3, figsize=(18, 14))
for row, (sk, k, dur) in zip(axs, SETS):
    (En, mn), (Ep, mp) = maps[(sk, 'dv>=2 (now)')], maps[(sk, PICK)]
    d = mp - mn; lim = max(abs(d).max(), 1)
    for ax, (arr, ttl, cm, lo, hi) in zip(row, [(mn, f'south-wind diff >= 2 m/s (now): {len(En)} events', 'viridis', 0, max(mn.max(), mp.max())),
                                                (mp, f'{PICK}: {len(Ep)} events', 'viridis', 0, max(mn.max(), mp.max())),
                                                (d, f'difference ({PICK} - now)', 'RdBu_r', -lim, lim)]):
        draw_relief(ax, E_, sea_); cmap = plt.get_cmap(cm); norm = plt.Normalize(lo, hi)
        for iy in range(NY):
            for ix in range(NX):
                v = arr[iy, ix]
                if v == 0 or (cm == 'viridis' and v < 0): continue
                xa, xb = px(CLON[ix] - 0.025), px(CLON[ix] + 0.025); ya, yb = py(CLAT[iy] + 0.025), py(CLAT[iy] - 0.025)
                ax.add_patch(plt.Rectangle((xa, ya), xb - xa, yb - ya, color=cmap(norm(v)), alpha=0.75, lw=0))
        ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(ttl, fontsize=12)
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.75, label='events per 0.05-deg cell')
    row[0].text(-0.04, 0.5, 'top 5%, >= 3 h' if sk == 'base' else 'top 3%, >= 6 h (clear)', transform=row[0].transAxes,
                rotation=90, va='center', ha='right', fontsize=14, fontweight='bold')
fig.suptitle(f'Wind condition: south-wind difference (now) vs {PICK} (cross-front convergence, any line orientation), Nov-Mar 2009/10-2024/25', fontsize=14)
fig.tight_layout(); fig.savefig(f'{Fg}/4_compare/wind_rule_maps.png', dpi=100)
