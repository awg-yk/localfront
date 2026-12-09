"""急変前後の気温変化と降水の整理(4パネル × 羽田・成田)。

使い方: python3 temp_rain.py <データフォルダ(out/data)> [<PNG出力先>]

対象: 急変事例(*_events.csv)。急変の開始時刻の月で DJF / MAM / JJA / SON の4季節に分ける(気象学の標準的な区分)。
定義:
    気温変化 dtemp = 急変後30分の平均気温 - 急変前30分の平均気温(detect.py で計算済み)
    気温変化の階級: dtemp <= -1℃ を「低下」、dtemp >= +1℃ を「上昇」、その間を「変化小」
    降水あり = 急変前60分(i-6〜i-1)または後60分(i〜i+5)の降水量合計が 0 mm より大きい
              (10分値12点の窓で、中央が急変の開始時刻)
    気候値(比較の基準) = 全期間の10分値について、同じ12点の窓の中に降水(>0 mm)がある割合を
              季節ごとに求めたもの(急変とは無関係に、ふつう何%の窓で降水があるか)
パネル(左から):
    1. 気温変化のヒストグラム(1℃刻み、±9℃で打ち切り。青=低下、灰=変化小、赤=上昇)
    2. 季節別の気温変化の階級の割合
    3. 季節別の降水あり割合(急変の前後 と 気候値 の比較)
    4. 降水の有無別の気温変化の階級の割合
出力: temp_rain.png、temp_rain.md(数値)
"""
import sys, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

O = sys.argv[1]
FIG = sys.argv[2] if len(sys.argv) > 2 else os.path.join(O, '..', 'figures')
os.makedirs(FIG, exist_ok=True)

SEAS4 = {'DJF': [12, 1, 2], 'MAM': [3, 4, 5], 'JJA': [6, 7, 8], 'SON': [9, 10, 11]}


def seas(m):
    """月(1〜12)から季節名(DJF/MAM/JJA/SON)を返す。"""
    return next(k for k, v in SEAS4.items() if m in v)


fig, axs = plt.subplots(2, 4, figsize=(22, 9)); L = []
for r, name in enumerate(['haneda', 'narita']):
    ev = pd.read_csv(f'{O}/{name}_events.csv', parse_dates=['t'])
    df = pd.read_pickle(f'{O}/{name}_clean.pkl')

    # --- 事例ごとの分類を付ける ------------------------------------------------
    ev['s'] = ev.t.dt.month.map(seas)                                     # 季節
    ev['cls'] = np.where(ev.dtemp <= -1, 'cooling (<=-1C)',               # 気温変化の階級
                         np.where(ev.dtemp >= 1, 'warming (>=1C)', 'steady'))
    rb = ev.rain_before.fillna(0); ra = ev.rain_after.fillna(0)           # 欠測は降水なし(0)として扱う
    ev['rain'] = (rb > 0) | (ra > 0)                                      # 前後どちらかで降水あり
    ev['rtype'] = np.select([(rb > 0) & (ra > 0), rb > 0, ra > 0],        # 降水のタイミングの内訳
                            ['before+after', 'before only', 'after only'], 'none')

    # --- 気候値: 全時刻について「12点の窓に降水がある」割合を季節別に求める -------
    # rolling(12) は「その時刻を末尾とする12点」、shift(-5) で窓を「i-6〜i+5」にずらす
    # (急変事例の降水の判定と同じ窓になる)。降水が欠測の時刻は除外する。
    w = ((df.rain > 0).astype(float).rolling(12, min_periods=1).sum().shift(-5) > 0)
    base = w[df.rain.notna()].groupby(df.index[df.rain.notna()].month.map(seas)).mean()

    # --- パネル1: 気温変化のヒストグラム --------------------------------------
    ax = axs[r, 0]
    edges = np.arange(-9, 10.1, 1)       # 1℃幅の区切り。±1℃の階級の境界が区切りと一致する
    c, _ = np.histogram(ev.dtemp.clip(-8.99, 8.99).dropna(), bins=edges)   # ±9℃超は端の棒に含める
    ctr = edges[:-1] + .5                 # 各棒の中心
    ax.bar(ctr, c, width=.9, color=['#3366aa' if e1 <= -1 else '#cc3344' if e0 >= 1 else '#999999'
                                    for e0, e1 in zip(edges[:-1], edges[1:])])
    for x_, v in zip(ctr, c):
        ax.text(x_, v, str(v), ha='center', va='bottom', fontsize=7)
    ax.set_xticks(edges[::2])
    ax.set_title(f'{name}: temperature change (after - before 30-min mean), n={ev.dtemp.notna().sum()}', fontsize=10)
    ax.set_xlabel('C (clipped at +-9)'); ax.set_ylabel('events')

    # --- パネル2: 季節別の気温変化の階級の割合 ---------------------------------
    ax = axs[r, 1]
    order = ['cooling (<=-1C)', 'steady', 'warming (>=1C)']; colr = ['#3366aa', '#999999', '#cc3344']
    T = pd.crosstab(ev.s, ev.cls).reindex(index=list(SEAS4), columns=order, fill_value=0)   # 季節×階級の件数
    P = T.div(T.sum(axis=1), axis=0) * 100                                                   # 季節内の割合(%)
    x = np.arange(len(SEAS4)); bw = .26
    for k, (cname, c_) in enumerate(zip(order, colr)):
        ax.bar(x + (k - 1) * bw, P[cname], bw, color=c_, label=cname)
        for xi, v, n_ in zip(x + (k - 1) * bw, P[cname], T[cname]):
            ax.text(xi, v, f'{v:.0f}%\n({n_})', ha='center', va='bottom', fontsize=7)   # 割合と件数
    ax.set_xticks(x); ax.set_xticklabels([f'{s}\n(n={T.loc[s].sum()})' for s in SEAS4])
    ax.set_ylim(0, max(P.values.max() * 1.25, 10)); ax.set_ylabel('% of events'); ax.legend(fontsize=7)
    ax.set_title(f'{name}: warming / steady / cooling by season', fontsize=10)

    # --- パネル3: 季節別の降水あり割合(急変の前後 vs 気候値) ---------------------
    ax = axs[r, 2]
    R = ev.groupby('s').rain.agg(['mean', 'sum', 'count']).reindex(list(SEAS4))   # 降水ありの割合・件数・事例数
    ax.bar(x - .18, R['mean'] * 100, .36, color='#557799', label='around shift (+-1h)')
    ax.bar(x + .18, base.reindex(list(SEAS4)).values * 100, .36, color='#bbbbbb', label='climatology (same window)')
    for xi, v, n_, c_ in zip(x - .18, R['mean'] * 100, R['sum'], R['count']):
        ax.text(xi, v, f'{v:.0f}%\n({n_}/{c_})', ha='center', va='bottom', fontsize=7)
    for xi, v in zip(x + .18, base.reindex(list(SEAS4)).values * 100):
        ax.text(xi, v, f'{v:.1f}%', ha='center', va='bottom', fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(list(SEAS4)); ax.set_ylabel('% with rain')
    ax.set_ylim(0, R['mean'].max() * 100 * 1.3); ax.legend(fontsize=7)
    ax.set_title(f'{name}: rain around shift vs climatology', fontsize=10)

    # --- パネル4: 降水の有無別の気温変化の階級の割合 -----------------------------
    ax = axs[r, 3]
    grp = ['rain', 'no rain']
    T2 = pd.crosstab(np.where(ev.rain, 'rain', 'no rain'), ev.cls).reindex(index=grp, columns=order, fill_value=0)
    P2 = T2.div(T2.sum(axis=1), axis=0) * 100
    x2 = np.arange(2)
    for k, (cname, c_) in enumerate(zip(order, colr)):
        ax.bar(x2 + (k - 1) * bw, P2[cname], bw, color=c_, label=cname)
        for xi, v, n_ in zip(x2 + (k - 1) * bw, P2[cname], T2[cname]):
            ax.text(xi, v, f'{v:.0f}%\n({n_})', ha='center', va='bottom', fontsize=7)
    ax.set_xticks(x2); ax.set_xticklabels([f'{g}\n(n={T2.loc[g].sum()})' for g in grp])
    ax.set_ylim(0, max(P2.values.max() * 1.25, 10)); ax.set_ylabel('% of events')
    ax.set_title(f'{name}: temperature change class by rain', fontsize=10)

    # --- 数値をテキストに書き出す ---------------------------------------------
    d = ev.dtemp.dropna()
    L += [f'## {name} (n={len(ev)})',
          f'気温変化(後-前30分平均): 平均 {d.mean():.2f}, 中央値 {d.median():.2f}, 標準偏差 {d.std():.2f}, 範囲 [{d.min():.1f}, {d.max():.1f}]',
          '階級: ' + ', '.join(f'{k} {v}件({v / len(ev) * 100:.0f}%)' for k, v in ev.cls.value_counts().items()),
          '季節別 気温変化階級(%):\n' + P.round(0).astype(int).to_string(),
          '降水(前後約1h): あり %d件 (%.0f%%), 内訳 %s' % (ev.rain.sum(), ev.rain.mean() * 100, ev.rtype.value_counts().to_dict()),
          '季節別 降水あり(%) 急変/気候値:\n' + pd.DataFrame({'event': (R['mean'] * 100).round(1),
                                                            'climatology': (base.reindex(list(SEAS4)) * 100).round(1)}).to_string(),
          '気温変化(中央値) 降水あり/なし: %.2f / %.2f ; 気温変化階級(%%):\n%s' % (
              ev[ev.rain].dtemp.median(), ev[~ev.rain].dtemp.median(), P2.round(0).astype(int).to_string()), '']

fig.tight_layout(); fig.savefig(f'{FIG}/temp_rain.png', dpi=90)
open(f'{O}/temp_rain.md', 'w').write('\n'.join(L)); print('\n'.join(L))
