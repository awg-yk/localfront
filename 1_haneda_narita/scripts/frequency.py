"""急変の月別・時別頻度の棒グラフ(観測期間で正規化)。時刻はJST。

使い方: python3 frequency.py <データフォルダ(out/data)> [<PNG出力先>]

対象: 急変事例(run_detect.py が作った *_events.csv)。急変の開始時刻で数える。
    月別: 月ごとの総件数 ÷ その月が観測された回数(≒年数) → 「件/月」
          (羽田は1994年4月開始なので、1〜3月は31年分、4〜12月は32年分になる)
    時別: 時刻(0〜23時)ごとの総件数 ÷ 観測期間の年数 → 「件/年」
    棒の上の数字は、正規化する前の総件数。
出力: frequency.png(上段=羽田、下段=成田 / 左=月別、右=時別)、frequency.md(数値)
"""
import sys, os, calendar
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

O = sys.argv[1]                                           # 入力フォルダ(pkl, csv)と md の出力先
FIG = sys.argv[2] if len(sys.argv) > 2 else os.path.join(O, '..', 'figures')   # PNG の出力先
os.makedirs(FIG, exist_ok=True)

fig, axs = plt.subplots(2, 2, figsize=(12, 9))
rows = []   # 後でテキスト(md)にまとめるための数値

for r, name in enumerate(['haneda', 'narita']):
    df = pd.read_pickle(f'{O}/{name}_clean.pkl')                          # 整形済み10分値(期間の把握に使う)
    ev = pd.read_csv(f'{O}/{name}_events.csv', parse_dates=['t'])        # 急変事例

    # --- 月ごとの「観測された月数」を求める(正規化の分母) ---------------------
    # 観測のある日を数え、月(1〜12)ごとに合計 → その月の日数(例: 1月=31)で割ると、
    # 「その月が何回分観測されたか」(≒年数)になる。2月は2001年(平年=28日)を基準にしている。
    days = pd.Series(1, index=df.index.normalize().unique())             # 観測のある日
    nd = days.groupby(days.index.month).sum()                             # 月ごとの観測日数
    yrs_m = pd.Series({m: nd[m] / calendar.monthrange(2001, m)[1] for m in range(1, 13)})

    ev['m'] = ev.t.dt.month      # 急変の開始時刻の月
    ev['h'] = ev.t.dt.hour       # 急変の開始時刻の時(JSTとして扱う)

    # --- 月別 ---------------------------------------------------------------
    cm = ev.m.value_counts().reindex(range(1, 13), fill_value=0)         # 月ごとの総件数
    per_month = cm / yrs_m                                                # 件/月

    # --- 時別 ---------------------------------------------------------------
    yrs = (df.index[-1] - df.index[0]).days / 365.25                      # 観測期間の年数
    ch = ev.h.value_counts().reindex(range(24), fill_value=0)            # 時刻ごとの総件数

    # --- 描画: 月別の棒(上に総件数) ---------------------------------------
    ax = axs[r, 0]
    ax.bar(range(1, 13), per_month.values, color='#557799'); ax.set_xticks(range(1, 13))
    for i, (v, c) in enumerate(zip(per_month.values, cm.values)):
        ax.text(i + 1, v, str(c), ha='center', va='bottom', fontsize=7)
    ax.set_title(f'{name}: events per month (label = total count)')
    ax.set_xlabel('month'); ax.set_ylabel('events / month')

    # --- 描画: 時別の棒(上に総件数)。数字がはみ出さないよう縦軸に余裕を持たせる ---
    ax = axs[r, 1]
    ax.bar(range(24), ch.values / yrs, color='#775533')
    for i, (v, c) in enumerate(zip(ch.values / yrs, ch.values)):
        ax.text(i, v, str(c), ha='center', va='bottom', fontsize=7)
    ax.set_ylim(top=(ch.values / yrs).max() * 1.1); ax.set_xticks(range(0, 24, 2))
    ax.set_title(f'{name}: events per year by hour (JST, label = total count)')
    ax.set_xlabel('hour'); ax.set_ylabel('events / year')

    rows.append((name, per_month, ch / yrs, cm, ch))

fig.tight_layout(); fig.savefig(f'{FIG}/frequency.png', dpi=90)

# --- 数値をテキストに書き出す(結果の確認・まとめ用) --------------------------
L = []
for name, pm, hy, cm, ch in rows:
    L += [f'## {name}',
          '月別 件/月: ' + ', '.join(f'{m}月:{v:.2f}' for m, v in pm.items()),
          '時別 件/年: ' + ', '.join(f'{h}時:{v:.2f}' for h, v in hy.items()),
          f'最頻月 {pm.idxmax()}月 ({pm.max():.2f}件/月), 最頻時 {hy.idxmax()}時 ({hy.max():.2f}件/年); '
          f'日中(10-19時)の割合 {ch.loc[10:19].sum() / ch.sum() * 100:.0f}%', '']
open(f'{O}/frequency.md', 'w').write('\n'.join(L)); print('\n'.join(L))
