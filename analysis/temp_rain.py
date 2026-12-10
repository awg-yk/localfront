"""急変前後の気温変化と降水を、1枚1つの問いで2枚の図にする。

使い方: python3 temp_rain.py <データフォルダ(out/data)> [<PNG出力先>]

対象: 急変事例(*_events.csv)。急変の開始時刻の月で DJF / MAM / JJA / SON の4季節に分ける。
定義:
    気温変化 dtemp = 急変後30分の平均気温 - 急変前30分の平均気温(detect.py で計算済み)
    気温変化の階級: dtemp <= -1℃ を cooling、dtemp >= +1℃ を warming、その間を no change
    降水あり = 急変前60分(i-6〜i-1)または後60分(i〜i+5)の降水量合計が 0 mm より大きい
              (10分値12点の窓で、中央が急変の開始時刻)

図A temp_change.png(問い: 急変で気温はどう変わるか)  上段=羽田、下段=成田
    左: 気温変化のヒストグラム(1℃刻み、±9℃で打ち切り。青=cooling、灰=no change、赤=warming)
    右: 季節別の cooling / no change / warming の割合(棒の上は 割合 と 件数)
図B rain_after1h.png / 図C rain_pm30min.png(問い: 急変の前後に、どのくらいの量の雨が何回あったか)
    左=羽田、右=成田。ヒストグラム: 横軸 = 窓の降水量合計(mm)を、気象庁の1時間降水量の区切り(1, 3, 10, 20, 30, 50 mm)で
    分けた階級 (0,1], (1,3], (3,10], (10,20], (20,30], (30,50], 50超(下限 < 値 <= 上限)。縦軸 = その階級に入る事例の数。
    10分降水量は0.5 mm刻みなので、最小の階級 (0,1] は 0.5 mm と 1.0 mm の事例。
    雨のなかった事例(0 mm)は棒に描かず、その数をパネルのタイトルに書く。
    図B: 窓 = 急変の後1時間(i〜i+5)。 図C: 窓 = 急変の前30分と後30分の計1時間(i-3〜i+2)。
    ※降水の頻度・降るときの量の時間変化(30分ごと)は図にせず、temp_rain.md に数値だけ残す。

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
DEF_R = 'number of wind-shift events by total rain (mm) in the 1 h after the shift  (class = lower < rain <= upper; boundaries follow JMA hourly-rain categories)'
DEF_C = 'number of wind-shift events by total rain (mm) in the 30 min before + 30 min after the shift  (class = lower < rain <= upper; boundaries follow JMA hourly-rain categories)'


def seas(m):
    """月(1〜12)から季節名(DJF/MAM/JJA/SON)を返す。"""
    return next(k for k, v in SEAS4.items() if m in v)


figA, axA = plt.subplots(2, 2, figsize=(14, 9))
figB, axB = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
figC, axC = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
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

    # === 図B: 急変の前後の降水量 ==============================================
    BIN = 3; NB = 6                                   # 30分(3点)ずつ、前後それぞれ6区間(=3時間)
    rv = df.rain.values                               # 10分降水量(mm)、欠測はNaN
    idx = df.index.get_indexer(ev.t)                  # 各事例の開始時刻が何番目の10分値か
    rows = []
    for i in idx:
        if i - NB * BIN < 0 or i + NB * BIN > len(rv):
            continue                                  # 前後3時間がデータの範囲外の事例は除く
        seg = rv[i - NB * BIN:i + NB * BIN].reshape(2 * NB, BIN)     # 12区間 × 3点
        # 各区間の降水量合計(mm/30分)。区間内が全部欠測なら NaN
        rows.append(np.where(np.isnan(seg).all(axis=1), np.nan, np.nansum(seg, axis=1)))
    Mrain = np.array(rows, float)
    amt = np.nanmean(Mrain, axis=0)                   # 区間ごとの降水量の事例平均(雨なしの事例は0 mm。md 用)
    with np.errstate(invalid='ignore'):
        wet = np.where(np.isnan(Mrain), np.nan, (Mrain > 0).astype(float))
        freq = np.nanmean(wet, axis=0) * 100          # 区間ごとの「雨があった事例の割合」(%)
        Mwet = np.where(Mrain > 0, Mrain, np.nan)     # 雨のあった区間だけ残す
        cond = np.nanmean(Mwet, axis=0)               # 雨のあった事例だけの平均降水量(mm/30分)
        nwet = np.sum(Mrain > 0, axis=0)              # その区間で雨があった事例の数
    # 参考の気候値(図には描かない): 月ごとの30分降水量の平均 → 事例の月で平均
    w30 = df.rain.rolling(BIN, min_periods=BIN).sum()
    pm = w30.groupby(df.index.month).mean()
    base_ev = pm.reindex(ev.t.dt.month).mean()

    # 1事例=1本の棒。窓の降水量合計が0 mmより大きい事例だけを、多い順に並べる(雨なしの件数はタイトルに書く)。
    # 図B: 窓=後1時間(i〜i+5)。図C: 窓=前30分+後30分(i-3〜i+2)。10分値は全部欠測の窓なら NaN にする。
    pm = np.array([np.nan if (i < 3 or i + 3 > len(rv) or np.isnan(rv[i - 3:i + 3]).all())
                   else np.nansum(rv[i - 3:i + 3]) for i in idx])
    for ax, vals, win, jp in [(axB[r], ev.rain_after.values, '1 h after', 'after'),
                              (axC[r], pm, '30 min before + 30 min after', 'pm30')]:
        v = vals[~np.isnan(vals)]
        nrain = int((v == 0).sum())                            # 窓に雨なしの事例数
        w = v[v > 0]                                           # 雨のあった事例の降水量
        EDGES = [0, 1, 3, 10, 20, 30, 50, np.inf]                 # 気象庁の1時間降水量の区切り
        cnt = np.array([((w > lo) & (w <= hi)).sum() for lo, hi in zip(EDGES[:-1], EDGES[1:])])  # 下限 < 値 <= 上限
        ax.bar(np.arange(len(cnt)), cnt, width=.8, color='#335577')
        for x_, c_ in zip(np.arange(len(cnt)), cnt):
            ax.text(x_, c_, str(c_), ha='center', va='bottom', fontsize=8)
        ax.set_xticks(range(len(cnt))); ax.set_xticklabels([f'{lo:g}-{hi:g}' if np.isfinite(hi) else f'>{lo:g}' for lo, hi in zip(EDGES[:-1], EDGES[1:])], fontsize=7)
        ax.set_xlabel('total rain in the window (mm)')
        if r == 0: ax.set_ylabel('number of events')
        ax.set_title(f'{name}: {len(w)} of {len(v)} events had rain in the {win} ({nrain} had none)', fontsize=10)
        if jp == 'pm30': L.append(f'{name}: 前後30分(計1時間)に雨のあった事例 {len(w)}/{len(v)}件, 10 mm超 {(w > 10).sum()}件, 最大 {w.max():.1f} mm, 中央値 {np.median(w):.1f} mm')
    R = ev.groupby('s').rain.agg(['mean', 'sum', 'count']).reindex(SN)   # md 用(前後60分の降水あり)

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
          '季節別 前後60分の降水あり(%): ' + str((R['mean'] * 100).round(1).to_dict()),
          '30分区間ごとの雨ありの割合(%)、-3h〜+3h: ' + ', '.join(f'{v:.1f}' for v in freq),
          '30分区間ごとの雨のあった事例だけの平均降水量(mm/30分): ' + ', '.join(f'{v:.2f}' for v in cond),
          '30分区間ごとの降水量の全事例平均(mm/30分、雨なしは0): ' + ', '.join(f'{v:.2f}' for v in amt) + f' / 参考: 気候値(同じ月の全30分間の平均) {base_ev:.2f} mm',
          '1時間降水量合計(mm) 前: 平均 %.2f, 後: 平均 %.2f / 雨のあった事例のみの後1時間の中央値 %.1f, 最大 %.1f' % (
              ev.rain_before.mean(), ev.rain_after.mean(), ev.rain_after[ev.rain_after > 0].median(), ev.rain_after.max()),
          '[本文用] 降水の有無別の気温変化: 中央値 降水あり %.2f / なし %.2f\n階級(%%):\n%s\n件数:\n%s' % (
              ev[ev.rain].dtemp.median(), ev[~ev.rain].dtemp.median(),
              P2.round(0).astype(int).to_string(), T2.to_string()), '']

figA.suptitle(DEF_T, fontsize=10, y=0.995); figA.tight_layout(rect=[0, 0, 1, 0.97])
figA.savefig(f'{FIG}/temp_change.png', dpi=90)
figB.suptitle(DEF_R, fontsize=10, y=0.995); figB.tight_layout(rect=[0, 0, 1, 0.93])
figB.savefig(f'{FIG}/rain_after1h.png', dpi=90)
figC.suptitle(DEF_C, fontsize=10, y=0.995); figC.tight_layout(rect=[0, 0, 1, 0.93])
figC.savefig(f'{FIG}/rain_pm30min.png', dpi=90)
open(f'{O}/temp_rain.md', 'w').write('\n'.join(L)); print('\n'.join(L))
