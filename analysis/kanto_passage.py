"""局地前線(気温と風の不連続)が地点を「通過した」ことの判定(試作)。

【判定の考え方】
  前線の通過 = 風と気温が短時間にずれる。ただし次の2点に注意が要る。
   (1) 通過の前から風が南寄りで、風向がほとんど変わらないことがある(2023-12-15 横浜: 南南西3〜4 m/s のまま
       気温だけ10〜30分で4℃上昇)。風向や南風成分のしきい値をまたぐ判定だと、こうした通過を拾えない。
   (2) 気温の急変だけで判定すると、日の出後の昇温(8〜10時)と日没後の降温(16〜17時)が大半を占める(放射による日変化)。
  そこで「日変化を除いた気温の急変」を主とし、風が弱い時を除く(放射による急変は風が弱い)。

【定義】  (i は10分値の番号。時刻はその10分間の終わり)
   d30  = 気温[i+3] - 気温[i-3]      (t の30分後 - 30分前)
   d90  = 気温[i+6] - 気温[i-3]      (持続の確認用: 60分後でも変化が残っているか)
   日変化の除去: 各地点で、同じ時刻(時・分)の d30 の中央値 を引いて 異常値 anom30 を得る(d90も同様)。
                 データが1か月分なら月内の中央値、複数の冬なら全冬の中央値(観測が増えるほど安定)。
   通過の候補: |anom30| >= DT_MIN(既定3℃)
                かつ anom90 が anom30 と同じ向きで |anom90| >= DT_MIN/2 (持続)
                かつ 後の30分(i..i+2)の平均風速 >= WS_MIN(既定3 m/s)
   まとめ: 候補が60分以内に続く場合は1事例とし、その中で |anom30| が最大の時刻を通過時刻 t_pass とする。
   種別 kind: anom30>0 なら 'warm'(暖気側が到達)、<0 なら 'cold'(冷気側が到達)

【付帯情報(判定には使わない)】
   S_b, S_a: 前後30分の南風成分 S=-風速*cos(風向) の平均(南風が正)、 wd_b, wd_a: 前後の平均風向(ベクトル平均)
   dp: 海面気圧の変化(i+2 - i-3, hPa)、 rain: 前後30分の降水量合計(mm)

【既定値は暫定】 DT_MIN=3℃、WS_MIN=3 m/s は、2023年12月の1か月で試して決めた暫定値。感度(件数)を出力して確認する。
【限界】 総観規模の前線(低気圧に伴う寒冷前線など)の通過も拾う。局地前線かどうかの区別は、別の基準(気圧・広域の風・天気図)が必要。

使い方:  python3 kanto_passage.py <データZIP> <データ出力先> <PNG出力先> [タグ]
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd

# 平野部の地点(統計の対象)。島(三宅島・大島・八丈島)と山地(秩父・奥日光)は参考扱い。
PLAIN = ['館山', '勝浦', '横浜', '千葉', '東京', '銚子', 'つくば', '熊谷', '水戸', '前橋', '宇都宮']


def south_comp(df):
    """南風成分 S(m/s) = -風速*cos(風向)。南風なら +風速。風速0(静穏)は 0。"""
    S = -df.ws * np.cos(np.radians(df.wd))
    return S.where(~(df.ws == 0), 0.0)


def _vmean(deg):
    x = deg.dropna()
    return np.nan if len(x) == 0 else float(np.degrees(np.arctan2(np.sin(np.radians(x)).mean(), np.cos(np.radians(x)).mean())) % 360)


def _anomaly(diff):
    """同じ時刻(時・分)の中央値を引く = 日変化の除去。"""
    return diff - diff.groupby([diff.index.hour, diff.index.minute]).transform('median')


def detect_passage(df, DT_MIN=3.0, WS_MIN=3.0, MERGE=6):
    """1地点の時系列 df(index=時刻, 列 temp, ws, wd, p_sea, rain)から通過事例の DataFrame を返す。"""
    T = df.temp
    anom30 = _anomaly(T.shift(-3) - T.shift(3))
    anom90 = _anomaly(T.shift(-6) - T.shift(3))
    ws_a = df.ws.rolling(3).mean().shift(-2)                         # 後30分(i..i+2)の平均風速
    ok = ((anom30.abs() >= DT_MIN) & (np.sign(anom90) == np.sign(anom30)) &
          (anom90.abs() >= DT_MIN / 2) & (ws_a >= WS_MIN))
    idx = np.flatnonzero(ok.fillna(False).values)
    if len(idx) == 0:
        return pd.DataFrame()
    groups = [[idx[0]]]
    for k in idx[1:]:
        (groups[-1].append(k) if k - groups[-1][-1] <= MERGE else groups.append([k]))
    S = south_comp(df); m3 = S.rolling(3).mean()
    rows = []
    for g in groups:
        j = g[int(np.argmax(anom30.iloc[g].abs().values))]
        wb, wa = df.wd.iloc[j - 3:j], df.wd.iloc[j:j + 3]
        rows.append(dict(t_pass=df.index[j], kind='warm' if anom30.iloc[j] > 0 else 'cold',
                         anom30=anom30.iloc[j], dT30=(T.shift(-3) - T.shift(3)).iloc[j],
                         S_b=m3.shift(1).iloc[j], S_a=m3.shift(-2).iloc[j], ws_a=ws_a.iloc[j],
                         wd_b=_vmean(wb), wd_a=_vmean(wa),
                         dp=(df.p_sea.iloc[j + 2] - df.p_sea.iloc[j - 3]) if j >= 3 and j + 2 < len(df) else np.nan,
                         rain=df.rain.iloc[j - 3:j + 3].sum()))
    return pd.DataFrame(rows).sort_values('t_pass').reset_index(drop=True)


if __name__ == '__main__':
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from kanto_load import load_zip
    from kanto_stations import ST
    ZIP, OD, FIG = sys.argv[1], sys.argv[2], sys.argv[3]
    TAG = sys.argv[4] if len(sys.argv) > 4 else 'test'
    A = load_zip(ZIP)
    allp = []
    for n, df in A.items():
        p = detect_passage(df)
        if len(p):
            p.insert(0, 'station', n); p.insert(1, 'plain', n in PLAIN); allp.append(p)
    P = pd.concat(allp, ignore_index=True)
    P.to_csv(f'{OD}/kanto_passages_{TAG}.csv', index=False, encoding='utf-8-sig')
    PL = P[P.plain]
    t0 = min(d.index.min() for d in A.values()); t1 = max(d.index.max() for d in A.values())
    L = [f'# 通過事例の検出結果({TAG})', '',
         f'期間: {t0:%Y-%m-%d} 〜 {t1:%Y-%m-%d}   判定: 日変化を除いた気温の30分変化 |anom30|>=3℃、持続、後の風速>=3 m/s(定義は kanto_passage.py)',
         f'統計の対象: 平野部11地点({"・".join(PLAIN)})。島と山地の地点は CSV に plain=False として入れてある。', '']
    cnt = PL.groupby(['station', 'kind']).size().unstack(fill_value=0).reindex(PLAIN).fillna(0).astype(int)
    L += ['## 地点別の件数(warm=暖気側の到達、cold=冷気側の到達)', cnt.to_string(), '']
    L += ['## 感度(平野11地点の件数): 行=気温変化のしきい値 DT_MIN、列=後の風速のしきい値 WS_MIN']
    L.append('        ' + ' '.join(f'WS>={w}' for w in (0, 2, 3, 4)))
    for dt in (2.0, 3.0, 4.0):
        L.append(f'DT>={dt:.0f}℃  ' + ' '.join(f'{sum(len(detect_passage(A[n], dt, w)) for n in PLAIN if n in A):6d}' for w in (0, 2, 3, 4)))
    L.append('')
    PL = PL.assign(day=PL.t_pass.dt.strftime('%m/%d'))
    L += ['## 通過があった日と地点(平野部。W=暖気側、C=冷気側)']
    for day, g in PL.groupby('day'):
        L.append(f"  {day}: " + ', '.join(f"{r.station}{'W' if r.kind=='warm' else 'C'}{r.t_pass:%H:%M}" for r in g.itertuples()))
    open(f'{OD}/kanto_passages_{TAG}.md', 'w').write('\n'.join(L)); print('\n'.join(L))

    # --- 図: 時刻(横)×地点(縦, 緯度順)。warm=赤▲、cold=青▼。大きさ=|anom30| ---
    order = sorted(PLAIN, key=lambda n: ST[n][1])
    ypos = {n: i for i, n in enumerate(order)}
    fig, ax = plt.subplots(figsize=(14, 5.5))
    for kind, mk, col, lab in (('warm', '^', '#d73027', 'warm-side arrival (temp up)'), ('cold', 'v', '#4575b4', 'cold-side arrival (temp down)')):
        q = PL[PL.kind == kind]
        ax.scatter(q.t_pass, [ypos[n] for n in q.station], marker=mk, c=col, s=q.anom30.abs() * 14, alpha=0.8, label=lab)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([f'{ST[n][0]} ({ST[n][1]:.2f}N)' for n in order], fontsize=8)
    ax.grid(alpha=0.3); ax.legend(fontsize=8, loc='upper right')
    ax.set_xlabel('JST (marker size = |temperature anomaly over +-30 min|)')
    ax.set_title(f'Front-passage candidates, plain stations ordered by latitude: {TAG}', fontsize=10)
    fig.tight_layout(); fig.savefig(f'{FIG}/kanto_passages_{TAG}.png', dpi=90)
