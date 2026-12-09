"""急変前後の気温変化と降水を、1枚1つの問いで2枚の図にする。

使い方: python3 temp_rain.py <データフォルダ(out/data)> [<PNG出力先>]

対象: 急変事例(*_events.csv)。急変の開始時刻の月で DJF / MAM / JJA / SON の4季節に分ける。
定義:
    気温変化 dtemp = 急変後30分の平均気温 - 急変前30分の平均気温(detect.py で計算済み)
    気温変化の階級: dtemp <= -1℃ を cooling、dtemp >= +1℃ を warming、その間を no change
    降水あり = 急変前60分(i-6〜i-1)または後60分(i〜i+5)の降水量合計が 0 mm より大きい
              (10分値12点の窓で、中央が急変の開始時刻)
    ふつうの時(比較の基準) = 全期間の10分値について、同じ12点の窓の中に降水(>0 mm)がある割合を
              季節ごとに求めたもの(急変とは無関係に、ふつう何%の窓で降水があるか)

図A temp_change.png(問い: 急変で気温はどう変わるか)  上段=羽田、下段=成田
    左: 気温変化のヒストグラム(1℃刻み、±9℃で打ち切り。青=cooling、灰=no change、赤=warming)
    右: 季節別の cooling / no change / warming の割合(棒の上は 割合 と 件数)
図B rain.png(問い: 急変は降水を伴いやすいか)  左=羽田、右=成田
    季節別に「急変の前後に降水がある割合」と「ふつうの時の割合」を並べる(棒の上は 割合 と 件数)

降水の有無と気温変化の関係(以前の4枚目のパネル)は図にせず、temp_rain.md に数値だけを残す。
出力: temp_change.png、rain.png、temp_rain.md(数値)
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
ORDER = ['cooling', 'no change', 'warming']                  # 気温変化の階級
COLR = {'cooling': '#3366aa', 'no change': '#999999', 'warming': '#cc3344'}
DEF_T = 'cooling: <= -1 C, no change: between, warming: >= +1 C  (after - before, 30-min means)'
DEF_R = 'rain = precipitation > 0 mm within 60 min before or after the shift'


def seas(m):
    """月(1〜12)から季節名(DJF/MAM/JJA/SON)を返す。"""
    return next(k for k, v in SEAS4.items() if m in v)


figA, axA = plt.subplots(2, 2, figsize=(14, 9))
figB, axB = plt.subplots(1, 2, figsize=(13, 5))
L = []
for r, name in enumerate(['haneda', 'narita']):
    ev = pd.read_csv(f'{O}/{name}_events.csv', parse_dates=['t'])
    df = pd.read_pickle(f'{O}/{name}_clean.pkl')

    # --- 事例ごとの分類 --------------------------------------------------------
    ev['s'] = ev.t.dt.month.map(seas)                                      # 季節
    ev['cls'] = np.where(ev.dtemp <= -1, 'cooling', np.where(ev.dtemp >= 1, 'warming', 'no change'))
    rb = ev.rain_before.fillna(0); ra = ev.rain_after.fillna(0)            # 欠測は降水なし(0)として扱う
    ev['rain'] = (rb > 0) | (ra > 0)                                       # 前後どちらかで降水あり
    ev['rtype'] = np.select([(rb > 0) & (ra > 0), rb > 0, ra > 0],         # 降水のタイミングの内訳(md 用)
                            ['before+after', 'before only', 'after only'], 'none')

    # --- ふつうの時の降水の割合: 全時刻について「12点の窓に降水がある」割合を季節別に ---
    # rolling(12) は「その時刻を末尾とする12点」、shift(-5) で窓を「i-6〜i+5」にずらす
    # (急変事例の降水の判定と同じ窓)。降水が欠測の時刻は除外する。
    w = ((df.rain > 0).astype(float).rolling(12, min_periods=1).sum().shift(-5) > 0)
    ok = df.rain.notna()
    base = w[ok].groupby(df.index[ok].month.map(seas)).mean().reindex(SN)

    # === 図A 左: 気温変化のヒストグラム ========================================
    ax = axA[r, 0]
    edges = np.arange(-9, 10.1, 1)        # 1℃幅。±1℃の階級の境界が区切りと一致する
    c, _ = np.histogram(ev.dtemp.clip(-8.99, 8.99).dropna(), bins=edges)   # ±9℃超は端の棒に含める
    ctr = edges[:-1] + .5
    ax.bar(ctr, c, width=.9, color=[COLR['cooling'] if e1 <= -1 else COLR['warming'] if e0 >= 1
                                    else COLR['no change'] for e0, e1 in zip(edges[:-1], edges[1:])])
    for x_, v in zip(ctr, c):
        if v: ax.text(x_, v, str(v), ha='center', va='bottom', fontsize=7)
    ax.set_xticks(edges[::2]); ax.set_xlabel('temperature change (C)'); ax.set_ylabel('number of events')
    ax.set_title(f'{name}: temperature change at wind shifts (n={ev.dtemp.notna().sum()})', fontsize=11)

    # === 図A 右: 季節別の階級の割合 ===========================================
    ax = axA[r, 1]
    T = pd.crosstab(ev.s, ev.cls).reindex(index=SN, columns=ORDER, fill_value=0)   # 季節 × 階級の件数
    P = T.div(T.sum(axis=1), axis=0) * 100                                          # 季節内の割合(%)
    x = np.arange(len(SN)); bw = .26
    for k, cname in enumerate(ORDER):
        ax.bar(x + (k - 1) * bw, P[cname], bw, color=COLR[cname], label=cname)
        for xi, v, n_ in zip(x + (k - 1) * bw, P[cname], T[cname]):
            ax.text(xi, v, f'{v:.0f}%\n({n_})', ha='center', va='bottom', fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels([f'{s}\n(n={T.loc[s].sum()})' for s in SN])
    ax.set_ylim(0, P.values.max() * 1.25); ax.set_ylabel('% of events in the season')
    ax.legend(fontsize=8, loc='upper left')
    ax.set_title(f'{name}: cooling / no change / warming by season', fontsize=11)

    # === 図B: 季節別の降水あり割合(急変 vs ふつうの時) ==========================
    ax = axB[r]
    R = ev.groupby('s').rain.agg(['mean', 'sum', 'count']).reindex(SN)   # 降水ありの割合・件数・事例数
    ax.bar(x - .18, R['mean'] * 100, .36, color='#557799', label='around wind shifts')
    ax.bar(x + .18, base.values * 100, .36, color='#bbbbbb', label='all times (same 2-hour window)')
    for xi, v, n_, c_ in zip(x - .18, R['mean'] * 100, R['sum'], R['count']):
        ax.text(xi, v, f'{v:.0f}%\n({n_}/{c_})', ha='center', va='bottom', fontsize=8)
    for xi, v in zip(x + .18, base.values * 100):
        ax.text(xi, v, f'{v:.0f}%', ha='center', va='bottom', fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(SN); ax.set_ylabel('% with rain')
    ax.set_ylim(0, max(R['mean'].max(), base.max()) * 100 * 1.3); ax.legend(fontsize=8, loc='upper left')
    ax.set_title(f'{name}: how often rain accompanies wind shifts', fontsize=11)

    # --- 数値をテキストに書き出す(本文用) ---------------------------------------
    d = ev.dtemp.dropna()
    T2 = pd.crosstab(np.where(ev.rain, 'rain', 'no rain'), ev.cls).reindex(index=['rain', 'no rain'],
                                                                            columns=ORDER, fill_value=0)
    P2 = T2.div(T2.sum(axis=1), axis=0) * 100
    L += [f'## {name} (n={len(ev)})',
          f'気温変化(後-前30分平均): 平均 {d.mean():.2f}, 中央値 {d.median():.2f}, 標準偏差 {d.std():.2f}, 範囲 [{d.min():.1f}, {d.max():.1f}]',
          '階級: ' + ', '.join(f'{k} {T[k].sum()}件({T[k].sum() / len(ev) * 100:.0f}%)' for k in ORDER),
          '季節別 気温変化階級(%):\n' + P.round(0).astype(int).to_string(),
          '降水(前後60分): あり %d件 (%.0f%%), 内訳 %s' % (ev.rain.sum(), ev.rain.mean() * 100, ev.rtype.value_counts().to_dict()),
          '季節別 降水あり(%) 急変/ふつうの時:\n' + pd.DataFrame({'event': (R['mean'] * 100).round(1),
                                                              'all_times': (base * 100).round(1)}).to_string(),
          '[本文用] 降水の有無別の気温変化: 中央値 降水あり %.2f / なし %.2f\n階級(%%):\n%s\n件数:\n%s' % (
              ev[ev.rain].dtemp.median(), ev[~ev.rain].dtemp.median(),
              P2.round(0).astype(int).to_string(), T2.to_string()), '']

figA.suptitle(DEF_T, fontsize=10, y=0.995); figA.tight_layout(rect=[0, 0, 1, 0.97])
figA.savefig(f'{FIG}/temp_change.png', dpi=90)
figB.suptitle(DEF_R, fontsize=10, y=0.995); figB.tight_layout(rect=[0, 0, 1, 0.94])
figB.savefig(f'{FIG}/rain.png', dpi=90)
open(f'{O}/temp_rain.md', 'w').write('\n'.join(L)); print('\n'.join(L))
