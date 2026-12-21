"""kanto_oka_method.py の結果を、岡(2026)の図37〜42と同じ形にまとめ、格子法とも比べる。
使い方: python3 kanto_oka_summary.py <data> <figures> <viewer> <標高タイルのフォルダ>
出力: <data>/oka_summary.md、<figures>/oka_method.png
"""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import kanto_grid as K
from kanto_dem import load_dem, draw_relief

D, Fg, VW, DEM = sys.argv[1:5]
H = pd.read_csv(f'{D}/oka_hourly.csv', parse_dates=['t']); Ev = pd.read_csv(f'{D}/oka_events.csv', parse_dates=['start', 'end'])
V = pd.read_csv(f'{D}/oka_speed.csv', parse_dates=['t'])
V['dir'] = np.where(V.v > 0, 'N', np.where(V.v < 0, 'S', '0')); V['dTb'] = V.dT.clip(upper=10.99).astype(int)
V['band'] = pd.cut((V.t.dt.hour - 1) % 24, [-1, 5, 12, 16, 23], labels=['1-6', '7-13', '14-17', '18-0'])
OKP = set(Ev.event[Ev.oka_period == 1])
spans_in = lambda E_: pd.concat([H[(H.t >= a) & (H.t <= b) & H.line] for a, b in zip(E_.start, E_.end)])
ins = spans_in(Ev)

# 格子法(基本の条件)との重なり(期間全体: 2009/10〜2024/25 の11〜3月)
R = np.load(f'{D}/nm_runs.npz'); runs = pd.DataFrame({k: R[k] for k in ('t', 'k', 'len', 'dv', 'de')}); runs['t'] = pd.to_datetime(runs.t)
grid_h = set(runs[(runs.k == 1) & (runs.len >= 50) & ((runs.dv >= 2) | (runs.de >= 2))].t)
MON = [11, 12, 1, 2, 3]


def block(E_, V_, title, nw):
    N, S_ = V_[V_.v > 0], V_[V_.v < 0]; I = spans_in(E_); oh = set(I.t)
    L = [f'## {title}', '',
         f'- 事例 {len(E_)}(1冬あたり {len(E_) / nw:.1f})、事例の中の時間 {len(I)}、継続時間の中央値 {E_.dur.median():.0f} 時間',
         f'- 速さ(⑥を満たす時間) {len(V_)}(北向き {len(N)}、南向き {len(S_)})',
         f'- 速さの平均 北向き {N.v.mean():.1f} km/h(中央値 {N.v.median():.1f})、南向き {-S_.v.mean():.1f} km/h(中央値 {-S_.v.median():.1f})。岡(2026)は南北とも約14 km/h',
         f'- |v| の分布: 2 km/h 未満 {(V_.v.abs() < 2).mean() * 100:.0f}%、2〜10 {V_.v.abs().between(2, 10, inclusive="left").mean() * 100:.0f}%、'
         f'10〜20 {V_.v.abs().between(10, 20, inclusive="left").mean() * 100:.0f}%、20以上 {(V_.v.abs() >= 20).mean() * 100:.0f}%',
         f'- 格子法(基本の条件)で前線がある時間との重なり: 岡の方法の時間の {len(oh & grid_h) / len(oh) * 100:.0f}%', '',
         '| ΔT | ' + ' | '.join(f'{d}' if d < 10 else '10以上' for d in range(3, 11)) + ' |', '|---' * 9 + '|',
         '| 北向き(回数) | ' + ' | '.join(str(((V_.dTb == d) & (V_.v > 0)).sum()) for d in range(3, 11)) + ' |',
         '| 南向き(回数) | ' + ' | '.join(str(((V_.dTb == d) & (V_.v < 0)).sum()) for d in range(3, 11)) + ' |',
         '| 北向き(平均 km/h) | ' + ' | '.join(f'{N[N.dTb == d].v.mean():.1f}' for d in range(3, 11)) + ' |',
         '| 南向き(平均 km/h) | ' + ' | '.join(f'{-S_[S_.dTb == d].v.mean():.1f}' for d in range(3, 11)) + ' |', '',
         '- 時刻別(北向き / 南向き): ' + '、'.join(f'{b}時 {((V_.band == b) & (V_.v > 0)).sum()} / {((V_.band == b) & (V_.v < 0)).sum()}' for b in ['1-6', '7-13', '14-17', '18-0']), '']
    return L


L = ['# 岡(2026)の検出方法①〜⑥の再現(時別値)', '',
     '目視の線の選び方は「+1 m/s の等値線(20 km以上)のうち、線の上の平均の温度傾度が最大の1本」に置きかえた。総観規模の前線の除外(目視)はしていない。',
     '期間は格子法の事例と同じ 2009/10〜2024/25 の16冬、11〜3月。岡と同じ期間・月(2013/14〜2022/23 の12〜2月)の分も別に示す。', '',
     '## 月別の事例数(16冬)', '', '| 月 | 11 | 12 | 1 | 2 | 3 |', '|---|---|---|---|---|---|',
     '| 岡の方法 | ' + ' | '.join(str((Ev.start.dt.month == m).sum()) for m in MON) + ' |', '']
SP = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start'])
L.insert(-1, '| 格子法(明瞭な前線) | ' + ' | '.join(str((SP.start.dt.month == m).sum()) for m in MON) + ' |')
L += block(Ev, V, '16冬・11〜3月(すべて)', 16)
L += block(Ev[Ev.oka_period == 1], V[V.event.isin(OKP)], '岡と同じ期間・月(2013/14〜2022/23 の12〜2月)', 9.25)
open(f'{D}/oka_summary.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
N, S_ = V[V.v > 0], V[V.v < 0]
# 図
E_, sea, px, py = load_dem(VW, DEM)
fig = plt.figure(figsize=(17, 9.5))
ax = fig.add_axes([0.01, 0.05, 0.36, 0.88]); draw_relief(ax, E_, sea)
for s in ins.pts:
    p = np.array([list(map(float, q.split(','))) for q in s.split(';')])
    ax.plot(px(p[:, 0] / K.KX + 140), py(p[:, 1] / K.KY + 36), color='#e2459a', lw=.6, alpha=.06)
ax.set_xlim(0, E_.shape[1]); ax.set_ylim(E_.shape[0], 0); ax.set_axis_off()
ax.set_title(f'(a) +1 m/s south-wind isoline chosen each hour (pink), {len(ins)} hours in {len(Ev)} events (Nov-Mar, 16 winters)', fontsize=10)
b3 = np.arange(3, 11); lab3 = [str(d) if d < 10 else '>=10' for d in b3]
a2 = fig.add_axes([0.42, 0.57, 0.26, 0.36])
a2.bar(b3 - .2, [((V.dTb == d) & (V.v > 0)).sum() for d in b3], .4, color='#ec4647', label='northward')
a2.bar(b3 + .2, [((V.dTb == d) & (V.v < 0)).sum() for d in b3], .4, color='#257de0', label='southward')
a2.set_xticks(b3, lab3); a2.set_xlabel('dT = Tateyama - Kumagaya (C)'); a2.set_ylabel('hours'); a2.legend(frameon=False, fontsize=9)
a2.set_title('(b) Northward / southward moves by dT (Oka Fig. 38)', fontsize=10)
a3 = fig.add_axes([0.72, 0.57, 0.26, 0.36])
for i, (x, col, lab) in enumerate(((N, '#ec4647', 'northward'), (S_, '#257de0', 'southward'))):
    data = [x[x.dTb == d].v.abs().values for d in b3]
    bp = a3.boxplot(data, positions=b3 + (-.2 if i == 0 else .2), widths=.35, patch_artist=True, showfliers=False)
    for p_ in bp['boxes']: p_.set_facecolor(col); p_.set_alpha(.5)
a3.set_xticks(b3, lab3); a3.set_xlabel('dT (C)'); a3.set_ylabel('|speed| (km/h)'); a3.set_title('(c) Speed by dT (Oka Fig. 41), red north / blue south', fontsize=10)
a4 = fig.add_axes([0.42, 0.08, 0.26, 0.36])
bands = ['1-6', '7-13', '14-17', '18-0']; xb = np.arange(4)
a4.bar(xb - .2, [((V.band == b) & (V.v > 0)).sum() for b in bands], .4, color='#ec4647')
a4.bar(xb + .2, [((V.band == b) & (V.v < 0)).sum() for b in bands], .4, color='#257de0')
a4.set_xticks(xb, [f'{b} JST' for b in bands]); a4.set_ylabel('hours'); a4.set_title('(d) Northward / southward moves by time of day (Oka Fig. 39)', fontsize=10)
a5 = fig.add_axes([0.72, 0.08, 0.26, 0.36]); e = np.arange(0, 51, 1)
a5.hist(V.v.abs(), bins=e, color='#8a8f98', edgecolor='white', linewidth=1)
a5.axvline(V.v.abs().mean(), color='#191919', ls='--', lw=1); a5.text(V.v.abs().mean() + .5, a5.get_ylim()[1] * .95, f'mean {V.v.abs().mean():.1f} km/h', fontsize=9, va='top')
a5.set_xlabel('|speed| (km/h, change of mean latitude per hour)'); a5.set_ylabel('hours'); a5.set_title('(e) Speed distribution (1 km/h bins)', fontsize=10)
for a_ in (a2, a3, a4, a5): a_.spines[['top', 'right']].set_visible(False)
fig.savefig(f'{Fg}/4_compare/oka_method.png', dpi=95)
