"""地上の格子法の前線(しきい値27通り)と、ウィンドプロファイラの前線の縦の構造(windprofiler_criterion.py で固定した判定)を照らし合わせる。
対象: 2009/10〜2024/25 の16冬(11〜3月)。60地点(2026-12-18 にやり直し。前は59地点・12〜2月・2020/21〜2024/25 の5冬)。
  2014年1〜2月は上空の風のデータがほとんどないので、その時刻は判定できない時刻として数えない。

地上の前線: nm_runs.npz の候補ライン(時刻、温度傾度のしきい値 上位10/5/3%、長さ、風の差 = 南風成分か東風成分の差の大きいほう)から、条件ごとに
  「前線のある時刻」を決め、MIN_H = 6時間以上続く区間(1時間の途切れは可)を事例とする(2026-12-21 に3時間から6時間へ。明瞭な前線の条件に統一)。
指標(判定できる時刻だけで数える)
  - 時刻: 地上の事例の時間のうち、上空で前線の構造がある割合(一致率)と、冬の全時間での割合(ふだんの割合)。比 = 一致率 / ふだんの割合
  - 事例: 地上の事例のうち、上空で前線の構造が1時間以上見えた割合(判定できる時間がない事例は除く)
  - 上空の事例: 上空で前線の構造が3時間以上続いた区間(1時間の途切れは可)のうち、地上の事例と重なる割合
  - 上空の部分だけの照合(一番独立な照合): 地上の風の並び(勝浦が南風 Vs>=+1、熊谷か水戸が北風 Vs<=-1)がそろった時刻に限り、
    判定Aの上空の部分(勝浦の下層が南風、北風の地点の上空1500 m以下に南風)が成り立つ割合を、地上の事例の時間とそれ以外の時間で比べる。
    地上の風の並びは両方に共通なので、差は上空の風(地上の検出に使っていない観測)だけから生じる。
使い方: python3 windprofiler_compare.py <data フォルダ> <figures フォルダ>
"""
import sys, itertools
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from kanto_grid_cells import event_spans

D, F = sys.argv[1], sys.argv[2]
LO, HI = pd.Timestamp('2009-11-01 01:00'), pd.Timestamp('2025-04-01 00:00')
idx = pd.date_range(LO, HI, freq='h'); idx = idx[idx.month.isin([11, 12, 1, 2, 3]) | ((idx.month == 4) & (idx.day == 1) & (idx.hour == 0))]

R = np.load(f'{D}/nm_runs.npz')
runs = pd.DataFrame({'t': pd.to_datetime(R['t']), 'thr': R['k'], 'len': R['len'], 'dv': R['dv'], 'de': R['de']})
# 風の差は「南風成分の差 dv または東風成分の差 de」の大きいほう(2026-12-21 から。dv >= x または de >= x と同じ)
runs['dv'] = np.maximum(runs['dv'], runs['de'].fillna(-np.inf))
runs = runs[(runs.t >= LO) & (runs.t <= HI)]
P = pd.read_csv(f'{D}/wp_front_structure_hourly.csv', parse_dates=['time'], index_col='time').reindex(idx)

MIN_H = 6
THR = {0: '10%', 1: '5%', 2: '3%'}; LS = (30, 50, 80); DVS = (1, 2, 3)
PERIODS = {'2009/10〜2018/19': (pd.Timestamp('2009-11-01'), pd.Timestamp('2019-04-01')),
           '2019/20〜2024/25': (pd.Timestamp('2019-11-01'), pd.Timestamp('2025-04-02'))}


def spans_mask(spans):
    m = pd.Series(False, index=idx)
    for a, b in spans: m[a:b] = True
    return m


def compare(pf):
    pfv = P[pf]; ok = pfv.notna(); base = pfv[ok].mean()
    pspans = event_spans((pfv == 1).fillna(False), 3, 1)
    out = []
    for thr, L, dv in itertools.product(THR, LS, DVS):
        r = runs[(runs.thr == thr) & (runs.len >= L) & (runs.dv >= dv)]
        front = pd.Series(idx.isin(r.t.unique()), index=idx)
        spans = event_spans(front, MIN_H, 1); m = spans_mask(spans)
        hit = pfv[m & ok].mean()
        ev = [pfv[a:b] for a, b in spans]; ev = [e for e in ev if e.notna().any()]
        ev_hit = np.mean([(e == 1).any() for e in ev]) if ev else np.nan
        p_hit = np.mean([m[a:b].any() for a, b in pspans]) if pspans else np.nan
        out.append(dict(pct=THR[thr], L=L, dv=dv, events=len(spans), ev_judged=len(ev), hours=int(m.sum()),
                        hour_agree=hit * 100, base=base * 100, ratio=hit / base, event_agree=ev_hit * 100,
                        wp_events=len(pspans), wp_events_found=p_hit * 100))
    return pd.DataFrame(out)


L_ = ['# 地上の格子法とウィンドプロファイラの照合(16冬 2009/10〜2024/25、11〜3月、60地点)', '',
      '上空の判定条件は windprofiler_criterion.py(2026-12-15 に照合の前に固定。月だけ11〜3月に広げた)。'
      '既定の地上の条件は 上位5%・50 km・2 m/s・6時間以上(226事例)。しきい値27通りの表もすべて6時間以上。参考に以前の2つの条件も出す。', '']
res = {}
for pf, name in (('PF', '判定A(地上の風を一番下の段に入れる)'), ('PFb', '判定B(上空の風だけ)')):
    T = compare(pf); res[pf] = T
    T.round(2).to_csv(f'{D}/wp_compare_{pf}.csv', index=False)
    L_ += [f'## {name}', '', T.round(1).to_string(index=False), '']
geo = (P.katsuura_Vs_sfc >= 1) & ((P.kumagaya_Vs_sfc <= -1) | (P.mito_Vs_sfc <= -1))
okg = P.PF.notna() & geo
rows = []
for thr, L, dv in itertools.product(THR, LS, DVS):
    r = runs[(runs.thr == thr) & (runs.len >= L) & (runs.dv >= dv)]
    m = spans_mask(event_spans(pd.Series(idx.isin(r.t.unique()), index=idx), MIN_H, 1))
    a = P.PF[okg & m]; b = P.PF[okg & ~m]
    rows.append(dict(pct=THR[thr], L=L, dv=dv, event_hours_geo=len(a), aloft_in_events=a.mean() * 100,
                     other_hours_geo=len(b), aloft_in_others=b.mean() * 100, geo_share_of_event_hours=geo[m].mean() * 100))
G_ = pd.DataFrame(rows); G_.round(1).to_csv(f'{D}/wp_compare_aloft_given_surface.csv', index=False)
# 主な2つの組(既定・明瞭な前線)を、期間ごとにも出す(前半と後半で結果が変わらないかの確かめ)
key = []
for name, k, L, dv, mh in (('既定(5%・50 km・2 m/s・6時間)', 1, 50, 2, 6), ('以前の統計用(5%・50 km・2 m/s・3時間)', 1, 50, 2, 3), ('以前の明瞭な前線(3%・50 km・2 m/s・6時間)', 2, 50, 2, 6)):
    r = runs[(runs.thr == k) & (runs.len >= L) & (runs.dv >= dv)]
    spans = event_spans(pd.Series(idx.isin(r.t.unique()), index=idx), mh, 1); m = spans_mask(spans)
    for pn, (a0, b0) in {'16冬': (LO, HI + pd.Timedelta('1h')), **PERIODS}.items():
        inp = (idx >= a0) & (idx < b0); okp = P.PF.notna() & inp
        sp = [(a, b) for a, b in spans if a0 <= a < b0]
        ev = [P.PF[a:b] for a, b in sp]; ev = [e for e in ev if e.notna().any()]
        a_ = P.PF[okg & m & inp]; b_ = P.PF[okg & ~m & inp]
        key.append(dict(条件=name, 期間=pn, 事例=len(sp), 判定できる事例=len(ev),
                        事例で構造が1時間以上=np.mean([(e == 1).any() for e in ev]) * 100 if ev else np.nan,
                        事例の時間の一致率=P.PF[okp & m].mean() * 100, ふだんの割合=P.PF[okp].mean() * 100,
                        比=P.PF[okp & m].mean() / P.PF[okp].mean(),
                        風の並びの時刻_事例=len(a_), 上空が成り立つ_事例=a_.mean() * 100,
                        風の並びの時刻_それ以外=len(b_), 上空が成り立つ_それ以外=b_.mean() * 100))
K_ = pd.DataFrame(key); K_.round(2).to_csv(f'{D}/wp_compare_key.csv', index=False)
L_ = L_[:3] + ['## 主な結果(判定A)', '', K_.round(1).to_string(index=False), ''] + L_[3:]
L_ += ['## 上空の部分だけの照合(地上の風の並びがそろった時刻に限る)', '',
       f'地上の風の並びがそろった時刻 {int(geo.sum())}、うち判定できる {int(okg.sum())}。', '', G_.round(1).to_string(index=False), '']
open(f'{D}/wp_compare.md', 'w').write('\n'.join(L_)); print('\n'.join(L_))

# 図: 横軸 = 地上の事例のうち上空でも構造が見えた割合、縦軸 = 上空の事例のうち地上で検出された割合
fig, axs = plt.subplots(1, 3, figsize=(19, 5.5))
mk = {30: 'o', 50: 's', 80: '^'}; col = {'10%': '#d95f02', '5%': '#1b9e77', '3%': '#7570b3'}
for ax, (pf, ttl) in zip(axs[:2], (('PF', 'A: surface wind + profiler'), ('PFb', 'B: profiler only'))):
    T = res[pf]
    for _, r in T.iterrows():
        s = 30 + 40 * (r.dv - 1)
        ax.scatter(r.event_agree, r.wp_events_found, marker=mk[r.L], s=s, color=col[r.pct], alpha=.8,
                   edgecolor='k' if (r.pct == '5%' and r.L == 50 and r.dv == 2) else 'none', linewidth=2)
    ax.set_xlabel('surface events with profiler front structure (%)')
    ax.set_ylabel('profiler episodes (>=3 h) overlapped by surface events (%)')
    ax.set_title(f'{ttl}   (base rate of structure {T.base.iloc[0]:.1f}% of hours)', fontsize=10); ax.grid(alpha=.3)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
h = [plt.Line2D([], [], color=c, marker='o', ls='', label=f'|grad T| top {p}') for p, c in col.items()]
h += [plt.Line2D([], [], color='gray', marker=m, ls='', label=f'length >= {l} km') for l, m in mk.items()]
h += [plt.Line2D([], [], color='gray', marker='o', ls='', ms=4 + 3 * (d - 1), label=f'wind diff >= {d} m/s') for d in DVS]
h += [plt.Line2D([], [], color='w', marker='o', mec='k', mew=2, ls='', label='current (5%, 50 km, 2 m/s)')]
axs[1].legend(handles=h, fontsize=8, loc='upper right')
ax = axs[2]
for _, r in G_.iterrows():
    ax.scatter(r.aloft_in_others, r.aloft_in_events, marker=mk[r.L], s=30 + 40 * (r.dv - 1), color=col[r.pct], alpha=.8,
               edgecolor='k' if (r.pct == '5%' and r.L == 50 and r.dv == 2) else 'none', linewidth=2)
ax.plot([0, 100], [0, 100], 'k--', lw=.8); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.grid(alpha=.3)
ax.set_xlabel('other hours (%)'); ax.set_ylabel('surface event hours (%)')
ax.set_title('Aloft part only, hours with Katsuura S wind and Kumagaya/Mito N wind at surface', fontsize=9)
fig.suptitle('Surface grid-method fronts vs. wind-profiler front structure, Nov-Mar 2009/10-2024/25 (16 winters, 60 stations)', fontsize=11)
fig.tight_layout(); fig.savefig(f'{F}/5_windprofiler/wp_compare.png', dpi=90)
