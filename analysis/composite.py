"""急変時刻を基準にした合成解析(コンポジット、前後6時間)。

使い方: python3 composite.py <データフォルダ(out/data)> [<PNG出力先>]

【注意】このスクリプトの季節区分は、初期の4区分(DJF/MAM/JJA/SON)のまま。
        その後に決めた3区分(NDJF/MASO/MJJA)には未対応。

処理の流れ:
    1. 各急変事例の開始時刻 i を 0 として、前後6時間(±36点)の 気温・風速・風の東西/南北成分・降水 を切り出す。
    2. 気温は、急変前30分の平均気温からの差(dT)にする。
    3. 事例を「全体」「季節」「昼夜」「気温変化の符号」「風向遷移(前→後、4象限)」で分け、
       グループごとに中央値(気温・風速)や降水頻度の時間変化を重ねて描く。
図(羽田・成田それぞれ): 5行 × 3列
    行 = 全体 / 季節 / 昼夜 / 気温変化の符号 / 風向遷移(件数の多い上位4種類)
    列 = 気温変化 dT(中央値と四分位範囲) / 風速(中央値と四分位範囲) / 降水頻度(>0 mm の割合)
出力: composite_haneda.png, composite_narita.png, composite_summary.md,
      *_events_ext.csv(事例に季節・昼夜・風向遷移などの分類を足したもの)
"""
import sys, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

O = sys.argv[1]
FIG = sys.argv[2] if len(sys.argv) > 2 else os.path.join(O, '..', 'figures')
os.makedirs(FIG, exist_ok=True)
W = 36   # 前後6時間 = 10分値で36点

# 月 → 季節名(4区分。上の注意を参照)
SEAS = {12: 'DJF', 1: 'DJF', 2: 'DJF', 3: 'MAM', 4: 'MAM', 5: 'MAM', 6: 'JJA', 7: 'JJA', 8: 'JJA',
        9: 'SON', 10: 'SON', 11: 'SON'}


def quad(d):
    """風向(度)を4象限(N/E/S/W)に分類する。N は 315°〜45°、E は 45°〜135°、など。"""
    return ['N', 'E', 'S', 'W'][int(((d + 45) % 360) // 90)]


def build(name):
    """1地点分の合成用データを作る。

    戻り値: (10分値 df, 分類を付けた事例 ev, 時系列を切り出した配列の辞書 out, 時間軸[時間])
    out[変数] は (事例数, 73点) の配列。列が急変の開始時刻 -36点〜+36点に対応する。
    """
    df = pd.read_pickle(f'{O}/{name}_clean.pkl')
    ev = pd.read_csv(f'{O}/{name}_events.csv', parse_dates=['t'])
    # 風速と風向から、風の東西成分 u と南北成分 v を作る(「風が吹いてくる向き」の成分なので符号は -)
    th = np.deg2rad(df.wdir)
    df['u'] = -df.ws * np.sin(th); df['v'] = -df.ws * np.cos(th)
    idx = df.index.get_indexer(ev.t)          # 各事例の開始時刻が 10分値の何番目か
    rel = np.arange(-W, W + 1)                # 開始時刻からの相対位置(点)

    out = {}
    for c in ['temp', 'ws', 'u', 'v', 'rain']:
        a = df[c].values
        M = np.full((len(ev), len(rel)), np.nan)
        for r, i in enumerate(idx):
            if i - W >= 0 and i + W < len(a):     # 前後6時間がデータの範囲内の事例だけ切り出す
                M[r] = a[i - W:i + W + 1]
        out[c] = M
    # 気温は「急変前30分の平均(開始点の直前3点)」からの差にして、事例間で比べやすくする
    base = np.nanmean(out['temp'][:, W - 3:W], axis=1)
    out['dT'] = out['temp'] - base[:, None]

    # 事例の分類(グループ分けに使う)
    ev['season'] = ev.t.dt.month.map(SEAS)
    ev['daynight'] = np.where(ev.t.dt.hour.between(8, 19), 'day', 'night')       # 8〜19時=昼、他=夜
    ev['pair'] = [quad(b) + '→' + quad(a) for b, a in zip(ev.before_dir, ev.after_dir)]   # 前→後の風向(4象限)
    ev['dTsign'] = np.where(ev.dtemp <= -1, 'cooling', np.where(ev.dtemp >= 1, 'warming', 'steady'))
    return df, ev, out, rel * 10 / 60         # 時間軸は「時間」単位に直す


def panel(axs, rel, out, mask, label, color):
    """1つのグループ(mask で選んだ事例)を、3つのパネルに重ねて描く。"""
    for ax, (c, tit) in zip(axs, [('dT', 'Temp change from pre-shift (C)'), ('ws', 'Wind speed (m/s)'),
                                  ('rain', 'Rain freq (>0 mm)')]):
        M = out[c][mask]
        if c == 'rain':
            # 降水は、各時刻で「降水>0 mm」だった事例の割合(%)
            y = np.nanmean(M > 0, axis=0) * 100
            ax.plot(rel, y, color=color, label=f'{label} (n={mask.sum()})')
        else:
            # 気温差・風速は、各時刻の中央値を線、25〜75%点の範囲を帯で描く
            y = np.nanmedian(M, axis=0)
            ax.plot(rel, y, color=color, label=f'{label} (n={mask.sum()})')
            ax.fill_between(rel, np.nanpercentile(M, 25, axis=0), np.nanpercentile(M, 75, axis=0),
                            color=color, alpha=.12)
        ax.axvline(0, color='k', lw=.6); ax.set_title(tit); ax.set_xlabel('hours from shift')


lines = []
for name in ['haneda', 'narita']:
    df, ev, out, rel = build(name)
    ev.to_csv(f'{O}/{name}_events_ext.csv', index=False)

    # グループ分けの定義(列名 → その列で分ける値)
    groups = {'season': ['DJF', 'MAM', 'JJA', 'SON'], 'daynight': ['day', 'night'],
              'dTsign': ['cooling', 'steady', 'warming']}
    top = ev.pair.value_counts().head(4).index.tolist()    # 風向遷移は件数の多い上位4種類だけ
    groups['pair'] = top

    fig, ax = plt.subplots(5, 3, figsize=(15, 20))
    panel(ax[0], rel, out, np.ones(len(ev), bool), 'all', 'k')       # 1行目: 全事例
    for r, (g, vals) in enumerate(groups.items(), start=1):          # 2行目以降: グループ別
        for v, col in zip(vals, plt.cm.tab10.colors):
            panel(ax[r], rel, out, (ev[g] == v).values, v, col)
        ax[r, 0].set_ylabel(g)
    for a in ax[:, 0]: a.legend(fontsize=7)
    for a in ax[:, 2]: a.set_ylim(bottom=0)                           # 降水頻度は 0 から
    fig.suptitle(f'{name}: composites around wind shift (median, IQR)'); fig.tight_layout()
    fig.savefig(f'{FIG}/composite_{name}.png', dpi=90); plt.close(fig)

    # --- 数値の要約 -----------------------------------------------------------
    base_rain = (df.rain > 0).mean() * 100                            # 全10分値で見た降水の頻度
    L = [f'## {name} (n={len(ev)})', f'降水(>0mm)10分値の気候学的頻度: {base_rain:.1f}%']
    # 急変の前後の時間帯ごとの降水頻度(時間軸 = 開始点からの相対位置)
    for tag, sl in [('前3h', slice(0, W - 3)), ('前1h', slice(W - 6, W)), ('後1h', slice(W, W + 6)),
                    ('後3h', slice(W, W + 18))]:
        L.append(f'  降水頻度 {tag}: {np.nanmean(out["rain"][:, sl] > 0) * 100:.1f}%')
    # 急変から1・2・3時間後の気温変化(急変前30分平均との差)
    for tag, i in [('+1h', W + 6), ('+2h', W + 12), ('+3h', W + 18)]:
        d = out['dT'][:, i]
        L.append(f'  気温変化(対前30分平均) {tag}: 中央値 {np.nanmedian(d):.2f}, 平均 {np.nanmean(d):.2f}')
    L.append('  風速: 急変前30分平均 %.1f → 急変後30分平均 %.1f m/s' % (ev.before_ws.mean(), ev.after_ws.mean()))
    for g in ['season', 'daynight', 'pair', 'dTsign']:
        L.append(f'  [{g}] ' + ', '.join(f'{k}:{n}' for k, n in ev[g].value_counts().items()))
    t = ev.groupby('season').dtemp.agg(['median', 'mean']).round(2)
    L.append('  季節別 気温変化(後-前) 中央値/平均:\n' + t.to_string())
    t = ev.groupby('daynight').dtemp.agg(['median', 'mean']).round(2)
    L.append('  昼夜別:\n' + t.to_string())
    t = ev.groupby('pair').dtemp.agg(['count', 'median']).round(2).sort_values('count', ascending=False).head(8)
    L.append('  風向遷移別(前→後, 象限):\n' + t.to_string())
    ev['rain_any'] = ev.rain_any.astype(bool)
    t = ev.groupby('season').rain_any.mean().mul(100).round(0)
    L.append('  季節別 前後1h降水あり(%): ' + t.to_dict().__str__())
    lines += L + ['']

open(f'{O}/composite_summary.md', 'w').write('\n'.join(lines)); print('\n'.join(lines))
