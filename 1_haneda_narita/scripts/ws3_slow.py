"""先生との相談(2026-12)で出た2点の確認。
  (1) 急変後の風速条件を 5 → 3 m/s にすると、成田・羽田の事例数がどれだけ増えるか。増える事例の特徴は5 m/s版と違うか。
  (2) ゆっくり風向が変わった場合、いまの急変の定義に当てはまるか(前提条件の確認)。

使い方: python3 ws3_slow.py <データフォルダ(out/data)>      出力: ws3_slow.md(数値のみ。図は作らない)

(1) detect() を min_ws=5 と min_ws=3 で実行して比べる。3 m/s版のうち5 m/s版に含まれない事例(=後の平均風速が3〜5 m/s)を「追加分」とし、
    気温変化・降水・月別/時別のピークを、5 m/s版と並べる。
(2a) 人工データ: 風速6 m/s一定で、風向が270°から T 分かけて直線的に変わる(変化量90°、135°、180°)系列を作り、detect() が拾うかを見る。
(2b) 実データ: 前後30分窓では拾われないが、より長い窓(前1時間の平均 vs 後1時間の平均を、間に1時間空けて)では90°以上変わっている
     「ゆっくりした変化」がどれだけあるかを数える。後の1時間平均風速が5 m/s以上のものだけ。
"""
import sys
import numpy as np, pandas as pd
from detect import detect, angdiff

O = sys.argv[1]
L = []

# ---------- (1) 風速条件 5 → 3 m/s -------------------------------------------
L.append('# (1) 急変後の風速条件 5 → 3 m/s')
res = {}
for name in ['haneda', 'narita']:
    df = pd.read_pickle(f'{O}/{name}_clean.pkl')
    yrs = (df.index.max() - df.index.min()).days / 365.25
    e5 = detect(df, min_ws=5.0); e3 = detect(df, min_ws=3.0)
    res[name] = (df, yrs, e5, e3)
    L.append(f'## {name}  (観測 {yrs:.1f} 年)')
    for lab, e in [('5 m/s以上', e5), ('3 m/s以上', e3)]:
        L.append(f'{lab}: {len(e)}件 (年 {len(e)/yrs:.1f}件)')
    L.append(f'3 m/s版は5 m/s版の {len(e3)/len(e5):.2f} 倍')
    add = e3[~e3.t.isin(e5.t)]            # 開始時刻が5 m/s版と一致しないものを追加分とする(近接事例のまとめ方の違いも含む)
    # 5 m/s版の事例と同じ時刻帯(±1時間)に入る追加分は、同じ現象の別の切り方の可能性があるので別に数える
    t5 = e5.t.values
    near = np.array([np.any(np.abs((t5 - t).astype('timedelta64[m]').astype(int)) <= 60) for t in add.t.values])
    L.append(f'追加分(開始時刻が5 m/s版と違うもの) {len(add)}件, そのうち5 m/s版の事例の±1時間以内 {near.sum()}件')
    new = add[~near]
    L.append(f'5 m/s版と重ならない純増 {len(new)}件(5 m/s版の {len(new)/len(e5):.2f} 倍)')

    def summ(e, lab):
        if len(e) == 0:
            return f'{lab}: 0件'
        cool = (e.dtemp <= -1).mean() * 100; warm = (e.dtemp >= 1).mean() * 100
        rain = ((e.rain_before.fillna(0) > 0) | (e.rain_after.fillna(0) > 0)).mean() * 100
        mo = e.t.dt.month.value_counts().sort_index(); hr = e.t.dt.hour.value_counts().sort_index()
        day = e.t.dt.hour.between(10, 19).mean() * 100
        return (f'{lab}: n={len(e)}, 後風速 中央値 {e.after_ws.median():.1f} m/s, 前風速 中央値 {e.before_ws.median():.1f} m/s, '
                f'気温変化 中央値 {e.dtemp.median():.2f} ℃ (cooling {cool:.0f}%, warming {warm:.0f}%), 前後60分に降水あり {rain:.0f}%, '
                f'最多月 {mo.idxmax()}月, 最多時 {hr.idxmax()}時, 10〜19時の割合 {day:.0f}%')
    L.append(summ(e5, '5 m/s版'))
    L.append(summ(new, '純増(3〜5 m/s)'))
    L.append(summ(e3, '3 m/s版 全体'))
    ms = e3.t.dt.month.value_counts().sort_index()
    L.append('3 m/s版の月別件数: ' + ', '.join(f'{m}月:{ms.get(m, 0)}' for m in range(1, 13)))
    L.append('')
L.append(f'年あたり件数の 成田/羽田 比: 5 m/s版 {len(res["narita"][2])/res["narita"][1] / (len(res["haneda"][2])/res["haneda"][1]):.2f}, '
         f'3 m/s版 {len(res["narita"][3])/res["narita"][1] / (len(res["haneda"][3])/res["haneda"][1]):.2f}')
L.append('')

# ---------- (2a) 人工データ: ゆっくり風向が変わる系列 --------------------------
L.append('# (2a) 人工データ: 風速6 m/s一定、風向が270°から T 分かけて直線的に変わる')
L.append('変化量 × 所要時間 T(分)。○=detect() が事例として拾う、×=拾わない')
idx = pd.date_range('2020-01-01', periods=60, freq='10min')       # 10分値で10時間分
Ts = [0, 10, 20, 30, 40, 60, 90, 120, 180]
hdr = '変化量 \\ T(分): ' + ' '.join(f'{t:>4d}' for t in Ts)
L.append(hdr)
for amp in [60, 90, 135, 180]:
    row = []
    for T in Ts:
        wd = np.full(len(idx), 270.0)
        k0 = 30                                                   # 変化の開始点
        for j in range(len(idx)):
            f = 1.0 if T == 0 and j >= k0 else (0.0 if j < k0 else min(1.0, (j - k0 + 1) * 10 / T)) if T > 0 else 0.0
            wd[j] = (270 + amp * f) % 360
        d = pd.DataFrame({'wdir': wd, 'ws': 6.0, 'temp': 20.0, 'rain': 0.0}, index=idx)
        row.append('○' if len(detect(d)) > 0 else '×')
    L.append(f'{amp:>3d}°           : ' + ' '.join(f'{c:>4s}' for c in row))
L.append('(T=0 は階段状の急変、T=10 は10分で変化。変化量90°ちょうどの系列は、条件が「90°以上」でも、直線的な変化の途中の点が前の平均から90°に届かないことがある)')
L.append('')

# ---------- (2b) 実データ: 30分窓では拾えないゆっくりした変化 --------------------
L.append('# (2b) 実データ: 前後30分窓の急変に含まれない「ゆっくりした風向変化」')
L.append('定義: 前1時間(i-6〜i-1)の平均風向と、1時間空けた後1時間(i+6〜i+11)の平均風向の差が90°以上、後1時間の平均風速が5 m/s以上。')
L.append('      このうち、±3時間以内に急変(5 m/s版)がある時刻は除き、近接(1時間以内)をまとめて事例数を数える。')
for name in ['haneda', 'narita']:
    df, yrs, e5, e3 = res[name]
    th = np.deg2rad(df.wdir.values)
    s = pd.DataFrame({'x': np.cos(th), 'y': np.sin(th), 'ws': df.ws.values}, index=df.index)
    r = s.rolling(6, min_periods=6).mean()
    bd = np.rad2deg(np.arctan2(r.y.shift(1), r.x.shift(1))) % 360            # 前1時間(i-6〜i-1)の平均風向
    ad = np.rad2deg(np.arctan2(r.y.shift(-11), r.x.shift(-11))) % 360        # 後1時間(i+6〜i+11)の平均風向
    aws = r.ws.shift(-11)
    cond = ((angdiff(ad, bd) >= 90) & (aws >= 5)).fillna(False).values
    ts = df.index[np.flatnonzero(cond)]
    # 5 m/s版の急変の±3時間以内を除く
    ok = np.array([not np.any(np.abs((e5.t.values - t.to_datetime64()).astype('timedelta64[m]').astype(int)) <= 180) for t in ts])
    ts = ts[ok]
    # 1時間以内に続くものを1事例にまとめる
    groups = []; last = None
    for t in ts:
        if last is None or (t - last) > pd.Timedelta('60min'): groups.append(t)    # 直前の候補から1時間より空いたら新しい事例
        last = t
    L.append(f'## {name}: ゆっくりした変化 {len(groups)}件 (年 {len(groups)/yrs:.1f}件)。参考: 急変(5 m/s版) {len(e5)}件 (年 {len(e5)/yrs:.1f}件)')
open(f'{O}/ws3_slow.md', 'w').write('\n'.join(L)); print('\n'.join(L))
