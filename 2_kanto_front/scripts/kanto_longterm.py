"""1990年からの35冬(1990/91〜2024/25)で、局地前線の事例の数・場所・月・時刻・動きが、今の16冬(2009/10〜)と同じになるかを比べる(2026-12-25、ユーザーの質問)。
事例: 今と同じ条件(海からの風 5 m/s 以上 + 前線の線 50 km 以上が6時間以上、1時間の途切れは可)。線は kanto_longterm_lines.py(全期間で欠けのない地点だけ)。
  総観規模の前線を外す手順(熊谷の上空の風の形、天気図の判定)は、2003年より前は上空の風の観測がないのでどの期間でも使わない。そのため今の300事例ではなく、外す前の340事例にあたる。
比べ方: 昔の19冬(1990/91〜2008/09)と今の16冬。差が偶然の範囲かどうかは、35冬を無作為に19冬と16冬に分けることを2000回くり返した幅と比べる。
丸め: 昔の一般のアメダスの風速は 1 m/s 単位なので、今の16冬の風を 1 m/s 単位に丸めた線でも事例を作り、その影響を見る。
出力: <data>/longterm.md、longterm_events.csv、longterm_winters.csv、<figures>/2_frequency/longterm_maps.png、longterm_bars.png
使い方: python3 kanto_longterm.py <hourly.pkl> <stations.csv> <data> <figures> <viewer> <標高タイルのフォルダ> <線の出力の頭 long> <同 round>"""
import sys, pickle
from multiprocessing import get_context
import numpy as np, pandas as pd
from scipy import stats
import kanto_grid as K, kanto_front_line as FL, kanto_profile_runs as PR, kanto_profile_events as PE
from kanto_profile_eval import events
HP, SPT, D, Fg, VW, DEM, LG, RD = sys.argv[1:9]; NY, NX = len(K.LAT), len(K.LON); rng = np.random.default_rng(0); PA = '1990/91〜2008/09(19冬)', '2009/10〜2024/25(16冬)'
win = lambda s: np.where(s.dt.month >= 11, s.dt.year, s.dt.year - 1); ov = lambda A, B: np.array([((B.start <= r.end) & (B.end >= r.start)).any() for r in A.itertuples()])


def build(R, off, cells, on, idx, lo=None):
    """線の表 R(条件の前)から事例と、事例ごとに通った格子"""
    k = np.flatnonzero(((R.len >= PE.L_MIN) & np.logical_or.reduce([f(R) for f in PE.LINE.values()])).values); t = R.t.values[k]; E = events(on & np.isin(idx.values, t), idx, PE.DUR)
    if lo is not None: E = E[E.start >= lo].reset_index(drop=True)
    M = np.zeros((len(E), NY * NX), np.float32)
    for i, (a, b) in enumerate(zip(E.start.values, E.end.values)):
        for q in k[np.searchsorted(t, a):np.searchsorted(t, b, 'right')]: M[i, cells[off[q]:off[q + 1]]] = 1
    E['winter'] = win(E.start); E['dur'] = ((E.end - E.start) / pd.Timedelta('1h')).astype(int) + 1; return E, M


def load(p, lo=None):
    s = pd.read_csv(f'{p}_sea.csv.gz', index_col=0, parse_dates=True); R = pd.read_csv(f'{p}_runs.csv.gz', parse_dates=['t']); z = np.load(f'{p}_cells.npz'); return build(R, np.r_[0, np.cumsum(z['n'])], z['cells'], s.max(axis=1).values > 0, s.index, lo)


def speed(i):
    import kanto_speed as KS
    H = pd.date_range(E.start[i], E.end[i], freq='h'); S_ = [KS.hour_state(t) for t in H]; v = pd.Series([KS.step_speed(a, b)[0] if a and b else np.nan for a, b in zip(S_[:-1], S_[1:])], dtype=float).dropna(); return v.rolling(3, center=True, min_periods=2).mean().abs().mean() if len(v) >= 3 else np.nan


if __name__ == '__main__':
    E, M = load(LG); Er, Mr = load(RD, pd.Timestamp('2009-11-01')); f = PR.flags(D); R0 = pd.read_csv(f'{D}/profile_runs.csv.gz', parse_dates=['t']); z = np.load(f'{D}/profile_runs_cells.npz'); E0, M0 = build(R0, np.r_[0, np.cumsum(z['n'])], z['cells'], (f.sea_cho | f.sea_tat).values, f.index); A300 = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end'])
    import kanto_speed as KS
    from kanto_common import load_stations
    A = pickle.load(open(HP, 'rb')); S = load_stations(SPT); drop = {'那須烏山', '常陸大宮', '下館', '成田', '羽田', '辻堂'}; KS.names = [n for n in S if n in A and n not in drop]; KS.A = {n: A[n][~A[n].index.duplicated()] for n in KS.names}; KS.xy = K.station_xy(S, KS.names); KS.mask = K.make_mask(KS.xy); KS.THR = PR.threshold(D); del A
    with get_context('fork').Pool(4) as p: E['activity'] = p.map(speed, range(len(E)), chunksize=4)
    old = (E.winter < 2009).values; Y = np.arange(1990, 2025); c = E.winter.value_counts().reindex(Y, fill_value=0); W = np.stack([M[(E.winter == y).values].sum(0) for y in Y]); o = Y < 2009; ms = KS.mask.ravel(); la = np.repeat(K.LAT, NX); lo = np.tile(K.LON, NY)
    r = lambda a, b: np.corrcoef(a[ms], b[ms])[0, 1]; mp = W[o].sum(0) / 19, W[~o].sum(0) / 16; sh = lambda x: x / x.sum() * 100
    mo = lambda e: sh(e.start.dt.month.value_counts().reindex([11, 12, 1, 2, 3], fill_value=0)); hb = lambda e: sh(pd.Series(np.bincount(e.start.dt.hour // 3, minlength=8)))
    fe = {'1冬あたりの事例数': lambda e, m, n: len(e) / n, '継続時間の中央値(時間)': lambda e, m, n: e.dur.median(), '動きの大きさの中央値(km/h)': lambda e, m, n: e.activity.median(), '北緯35.8°以南の割合(%)': lambda e, m, n: m[:, la <= 35.8 + 1e-6].sum() / m.sum() * 100}
    fe.update({f'{k}月の割合(%)': (lambda e, m, n, k=k: (e.start.dt.month == k).mean() * 100) for k in (11, 12, 1, 2, 3)}); fe.update({f'開始が{3 * h}〜{3 * h + 3}時の割合(%)': (lambda e, m, n, h=h: (e.start.dt.hour // 3 == h).mean() * 100) for h in range(8)})
    we = E.winter.values - 1990; obs = {k: (g(E[old], M[old], 19), g(E[~old], M[~old], 16)) for k, g in fe.items()}; per, pr = {k: [] for k in fe}, []
    for _ in range(2000):
        q = np.zeros(35, bool); q[rng.choice(35, 19, replace=False)] = True; s = q[we]; pr.append(r(W[q].sum(0), W[~q].sum(0)))
        for k, g in fe.items(): per[k].append(g(E[~s], M[~s], 16) - g(E[s], M[s], 19)) if '以南' not in k else None
    k = '北緯35.8°以南の割合(%)'; num, den = M[:, la <= 35.8 + 1e-6].sum(1), M.sum(1)
    for _ in range(2000): q = np.zeros(35, bool); q[rng.choice(35, 19, replace=False)] = True; s = q[we]; per[k].append((num[~s].sum() / den[~s].sum() - num[s].sum() / den[s].sum()) * 100)
    L = ['# 1990年からの35冬との比べ', '', f'使う地点 {len(KS.names)}。総観規模の前線は外していない(どの期間も同じ扱い)。', '', f'- 35冬の事例 {len(E)}(昔の19冬 {old.sum()}、今の16冬 {(~old).sum()})',
         f'- 今の16冬で、地点を減らす前(60地点)の {len(E0)} 事例との重なり: {ov(E0, E[~old]).sum()} / {len(E0)}。地図の相関 {r(M0.sum(0), M[~old].sum(0)):.2f}。採用した300事例のうち重なる {ov(A300, E).sum()}',
         f'- 今の16冬の風速を 1 m/s 単位に丸めると {len(Er)} 事例(丸めないと {(~old).sum()})。地図の相関 {r(Mr.sum(0), M[~old].sum(0)):.2f}', f'- 昔と今の地図(1冬あたりの事例数)の相関 {r(*mp):.2f}(35冬を無作為に分けたとき: 中央値 {np.median(pr):.2f}、2.5% {np.percentile(pr, 2.5):.2f})']
    tr = stats.linregress(Y, c.values); kt = stats.kendalltau(Y, c.values); L += [f'- 1冬あたりの数の変化: 10年で {tr.slope * 10:+.1f} 事例(Kendall τ={kt.statistic:.2f}、p={kt.pvalue:.2f})。最少 {c.min()}({c.idxmin()}/{(c.idxmin() + 1) % 100:02d})、最多 {c.max()}({c.idxmax()}/{(c.idxmax() + 1) % 100:02d})']
    s0 = pd.read_csv(f'{LG}_sea.csv.gz', index_col=0, parse_dates=True); R1 = pd.read_csv(f'{LG}_runs.csv.gz', parse_dates=['t']); s0['or'] = s0.max(axis=1); s0['ln'] = s0.index.isin(R1.t[(R1.len >= PE.L_MIN) & np.logical_or.reduce([f_(R1) for f_ in PE.LINE.values()])]) & (s0['or'] > 0); hw = s0.groupby(win(s0.index.to_series())).sum()
    for n, k in (('銚子の海からの風の時間', 'cho'), ('館山の海からの風の時間', 'tat'), ('どちらかの風の時間', 'or'), ('そのうち線もある時間', 'ln')): a, b = hw[k][hw.index < 2009], hw[k][hw.index >= 2009]; L.append(f'- {n}(1冬あたり): 昔 {a.mean():.0f}、今 {b.mean():.0f}(p={stats.mannwhitneyu(a, b).pvalue:.2f})')
    for n, m in zip(PA, mp): j = np.argmax(m); L.append(f'- 一番多い格子 {n}: {la[j]:.2f}°N {lo[j]:.2f}°E、1冬あたり {m[j]:.1f}')
    L += ['', '| | 昔の19冬 | 今の16冬 | 差 | 無作為に分けたときの差の幅(95%) | p |', '|---|---|---|---|---|---|']
    for k, (a, b) in obs.items(): d = np.array(per[k]); L.append(f'| {k} | {a:.1f} | {b:.1f} | {b - a:+.1f} | {np.percentile(d, 2.5):+.1f}〜{np.percentile(d, 97.5):+.1f} | {(abs(d - d.mean()) >= abs(b - a - d.mean())).mean():.2f} |')
    open(f'{D}/longterm.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L)); E.round(2).to_csv(f'{D}/longterm_events.csv', index=False); pd.DataFrame(dict(winter=Y, events=c.values)).to_csv(f'{D}/longterm_winters.csv', index=False)

    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from kanto_dem import load_dem
    plt.rcParams.update({'font.family': 'IPAGothic', 'font.size': 14}); INK, B1, B2 = '#14213D', '#9FB3C8', '#2F5D8A'; Z, sea, px, py = load_dem(VW, DEM)
    fig, ax = plt.subplots(1, 2, figsize=(13, 6.9), layout='constrained'); cm, nr = plt.get_cmap('YlOrRd'), plt.Normalize(0, max(m.max() for m in mp))
    for a, m, n, e in zip(ax, mp, PA, (old, ~old)):
        a.imshow(sea.astype(float), cmap=ListedColormap(['#F6F4EE', '#D3E4F2']), extent=(0, Z.shape[1], Z.shape[0], 0), interpolation='nearest'); C = m.reshape(NY, NX)
        for i, j in zip(*np.nonzero(C >= .3)): xa, xb, ya, yb = px(K.LON[j] - .025), px(K.LON[j] + .025), py(K.LAT[i] + .025), py(K.LAT[i] - .025); a.add_patch(plt.Rectangle((xa, ya), xb - xa, yb - ya, color=cm(nr(C[i, j])), alpha=.85, lw=0))
        a.contour(sea.astype(float), levels=[.5], colors=INK, linewidths=1.1); a.set_xlim(px(138.95), px(140.95)); a.set_ylim(min(py(34.85), Z.shape[0]), py(36.8)); a.set_xticks([]); a.set_yticks([]); a.set_title(f'{n} {e.sum()}事例', fontsize=17, color=INK)
    fig.colorbar(plt.cm.ScalarMappable(nr, cm), ax=ax, shrink=.75, pad=.01).set_label('1冬あたりの事例数(格子ごと)', fontsize=15); fig.savefig(f'{Fg}/2_frequency/longterm_maps.png', dpi=120, facecolor='white'); plt.close(fig)
    fig, ax = plt.subplot_mosaic('AA;BC', figsize=(13, 7.6), layout='constrained'); ax['A'].bar(Y, c, color=np.where(o, B1, B2), width=.8); ax['A'].set_xticks(Y[::3], [f'{y}/{(y + 1) % 100:02d}' for y in Y[::3]]); ax['A'].set_title('冬ごとの事例数(破線 = それぞれの期間の平均)', loc='left', color=INK)
    for q, k in ((o, B1), (~o, B2)): ax['A'].plot([Y[q][0] - .5, Y[q][-1] + .5], [c.values[q].mean()] * 2, color=INK, ls='--', lw=1.5)
    for k, g, x, t in (('B', mo, [f'{m}月' for m in (11, 12, 1, 2, 3)], '月ごとの割合(%)'), ('C', hb, [f'{3 * h}〜{3 * h + 3}時' for h in range(8)], '開始時刻の割合(%)')):
        i = np.arange(len(x)); ax[k].bar(i - .2, g(E[old]).values, .38, color=B1, label='1990/91〜2008/09'); ax[k].bar(i + .2, g(E[~old]).values, .38, color=B2, label='2009/10〜2024/25'); ax[k].set_xticks(i, x, fontsize=12 if k == 'C' else 14); ax[k].set_title(t, loc='left', color=INK)
    ax['C'].legend(frameon=False)
    for a in ax.values(): a.spines[['top', 'right']].set_visible(False)
    fig.savefig(f'{Fg}/2_frequency/longterm_bars.png', dpi=120, facecolor='white')
