"""気温変化を、前後1時間の平均で計算し直した版(temp_change.png の窓違い)と、30分平均との比較。

使い方: python3 temp_window.py <データフォルダ(out/data)> [<PNG出力先>]

定義(temp_change.png と窓の長さだけが違う):
    気温変化 = 急変の後 N 点の平均気温 - 急変の前 N 点の平均気温
    前 = i-N 〜 i-1、後 = i 〜 i+N-1(i は急変の開始点)。N=3 が30分(従来)、N=6 が1時間。
    階級は従来どおり -1℃以下=cooling、+1℃以上=warming、その間=no change。
    窓の範囲が全部欠測の事例は NaN(階級に入れない)。
出力: temp_change_1h.png(従来と同じ2x2の構成)、temp_window.md(窓ごとの階級割合・中央値の比較)
"""
import sys, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

O = sys.argv[1]
FIG = sys.argv[2] if len(sys.argv) > 2 else os.path.join(O, '..', 'figures')
os.makedirs(FIG, exist_ok=True)
SEAS4 = {'DJF': [12, 1, 2], 'MAM': [3, 4, 5], 'JJA': [6, 7, 8], 'SON': [9, 10, 11]}
SN = list(SEAS4)
ORDER = ['cooling', 'no change', 'warming']
COLR = {'cooling': '#3366aa', 'no change': '#999999', 'warming': '#cc3344'}
seas = lambda m: next(k for k, v in SEAS4.items() if m in v)


def dtemp(df, idx, n):
    """各開始点について、後n点の平均 - 前n点の平均。窓が範囲外・全欠測なら NaN。"""
    t = df.temp.values; out = []
    for i in idx:
        if i - n < 0 or i + n > len(t):
            out.append(np.nan); continue
        b, a = t[i - n:i], t[i:i + n]
        out.append(np.nan if np.isnan(b).all() or np.isnan(a).all() else np.nanmean(a) - np.nanmean(b))
    return np.array(out)


def cls(d):
    return np.where(d <= -1, 'cooling', np.where(d >= 1, 'warming', 'no change'))


fig, ax_ = plt.subplots(2, 2, figsize=(14, 9))
L = []
for r, name in enumerate(['haneda', 'narita']):
    ev = pd.read_csv(f'{O}/{name}_events.csv', parse_dates=['t'])
    df = pd.read_pickle(f'{O}/{name}_clean.pkl')
    idx = df.index.get_indexer(ev.t)
    ev['s'] = ev.t.dt.month.map(seas)
    L.append(f'## {name} (n={len(ev)})')
    for n, lab in [(3, '30分平均'), (6, '1時間平均')]:
        d = pd.Series(dtemp(df, idx, n)).dropna()
        c = pd.Series(cls(d.values), index=d.index)
        pct = c.value_counts(normalize=True).reindex(ORDER, fill_value=0) * 100
        L.append(f'{lab}: 中央値 {d.median():.2f}, 平均 {d.mean():.2f}, 標準偏差 {d.std():.2f} / '
                 + ', '.join(f'{k} {pct[k]:.0f}%' for k in ORDER) + f' (n={len(d)})')
        if n == 6:
            ev['d1h'] = dtemp(df, idx, 6); ev['c1h'] = cls(ev.d1h)
            ev.loc[ev.d1h.isna(), 'c1h'] = np.nan
    # 30分平均との差(同じ事例どうし)
    both = ev.dropna(subset=['d1h', 'dtemp'])
    L.append(f'30分平均と1時間平均の気温変化の相関 {np.corrcoef(both.dtemp, both.d1h)[0, 1]:.2f}, '
             f'階級が変わる事例 {(cls(both.dtemp.values) != cls(both.d1h.values)).sum()}件 / {len(both)}件')
    # 図: 左=ヒストグラム、右=季節別の階級割合(1時間平均)
    a = ax_[r, 0]
    edges = np.arange(-9, 10.1, 1)
    cnt, _ = np.histogram(ev.d1h.dropna().clip(-8.99, 8.99), bins=edges)
    ctr = edges[:-1] + .5
    a.bar(ctr, cnt, width=.9, color=[COLR['cooling'] if e1 <= -1 else COLR['warming'] if e0 >= 1 else COLR['no change']
                                     for e0, e1 in zip(edges[:-1], edges[1:])])
    for x_, v in zip(ctr, cnt):
        if v: a.text(x_, v, str(v), ha='center', va='bottom', fontsize=7)
    a.set_xticks(edges[::2]); a.set_xlabel('temperature change (C)'); a.set_ylabel('number of events')
    a.set_title(f'{name}: temperature change, 1 h means (n={ev.d1h.notna().sum()})', fontsize=11)
    a = ax_[r, 1]
    T = pd.crosstab(ev.s[ev.d1h.notna()], ev.c1h.dropna()).reindex(index=SN, columns=ORDER, fill_value=0)
    P = T.div(T.sum(axis=1), axis=0) * 100
    x = np.arange(len(SN)); bw = .26
    for k, cn in enumerate(ORDER):
        a.bar(x + (k - 1) * bw, P[cn], bw, color=COLR[cn], label=cn)
        for xi, v, n_ in zip(x + (k - 1) * bw, P[cn], T[cn]):
            a.text(xi, v, f'{v:.0f}%\n({n_})', ha='center', va='bottom', fontsize=7)
    a.set_xticks(x); a.set_xticklabels([f'{s}\n(n={T.loc[s].sum()})' for s in SN])
    a.set_ylim(0, P.values.max() * 1.25); a.set_ylabel('% of events in the season'); a.legend(fontsize=8, loc='upper left')
    a.set_title(f'{name}: cooling / no change / warming by season (1 h means)', fontsize=11)
    L += ['季節別(1時間平均) 階級割合(%):\n' + P.round(0).astype(int).to_string(), '']

fig.suptitle('cooling: <= -1 C, no change: between, warming: >= +1 C  (mean of 1 h after - mean of 1 h before)', fontsize=10, y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.97]); fig.savefig(f'{FIG}/temp_change_1h.png', dpi=90)
open(f'{O}/temp_window.md', 'w').write('\n'.join(L)); print('\n'.join(L))
