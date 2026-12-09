"""風向急変の抽出。

急変の条件(すべてを満たした時刻を「急変の候補」とする):
  1. 急変前30分(3点)の平均風向と、急変後30分(3点)の平均風向の差が 90°以上
  2. 急変後の3点それぞれの風向が、前の平均風向から 90°以上離れている(=30分以上継続)
  3. 急変後30分の平均風速が 5 m/s 以上
  4. 急変前30分の平均風速が 2 m/s 以上(風が弱いと風向が不安定で、見かけの急変が混ざるため)
近接する候補は1つの事例にまとめ、最初の時刻を急変の開始時刻とする。

時刻 i を「急変の開始時刻(後の窓の最初の点)」として次の窓を考える(10分値で n=3 点):
    前の窓: [i-3, i-1]   後の窓: [i, i+2]
"""
import numpy as np, pandas as pd


def angdiff(a, b):
    """2つの角度(度)の差の絶対値を 0〜180° で返す(359°と1°の差は2°)。"""
    return np.abs((a - b + 180) % 360 - 180)


def detect(df, min_diff=90, min_ws=5.0, n=3, merge_gap=6, min_before_ws=2.0):
    """急変事例を抽出して DataFrame で返す。

    df        : load.load() の出力(列 wdir, ws, temp, rain)
    min_diff  : 風向差の閾値(度)
    min_ws    : 急変後の平均風速の閾値(m/s)
    min_before_ws : 急変前の平均風速の下限(m/s)。弱風時の風向の揺らぎを除くため
    n         : 前後の窓の点数(3点=30分)
    merge_gap : この点数(6点=60分)以内に続く候補を同じ事例とみなす
    """
    # --- 風向の平均を取る準備 ---------------------------------------------
    # 風向は 359° と 1° が近いなど円環量なので、そのまま平均できない。
    # 風向を単位ベクトル (cos, sin) に直して平均し、あとで角度に戻す(ベクトル平均)。
    th = np.deg2rad(df['wdir'].values); ws = df['ws'].values
    x, y = np.cos(th), np.sin(th)
    s = pd.DataFrame({'x': x, 'y': y, 'ws': ws}, index=df.index)

    # 各時刻を末尾とする n点の移動平均。窓内に欠測が1点でもあれば NaN(min_periods=n)
    r = s.rolling(n, min_periods=n).mean()

    # shift(1) すると時刻 i に「i-n〜i-1 の平均」が来る → 前の窓の平均風向
    before_dir = np.rad2deg(np.arctan2(r['y'].shift(1), r['x'].shift(1))) % 360
    # shift(-(n-1)) すると時刻 i に「i〜i+n-1 の平均」が来る → 後の窓の平均風向
    after_dir = np.rad2deg(np.arctan2(r['y'].shift(-(n-1)), r['x'].shift(-(n-1)))) % 360
    # 後の窓の平均風速(風速は単純な算術平均)
    after_ws = r['ws'].shift(-(n-1))
    # 前の窓の平均風速(時刻 i に「i-n〜i-1 の平均」が来る)
    before_ws = r['ws'].shift(1)

    # --- 急変の条件を判定 ---------------------------------------------------
    wd = df['wdir']
    # 条件1: 前後の平均風向の差が閾値以上
    cond = angdiff(after_dir, before_dir) >= min_diff
    # 条件2: 後の窓の各点(i, i+1, i+2)が、前の平均風向から閾値以上離れている
    for k in range(n):
        cond &= angdiff(wd.shift(-k), before_dir) >= min_diff
    # 条件3: 後の窓の平均風速が閾値以上
    cond &= after_ws >= min_ws
    # 条件4: 前の窓の平均風速が下限以上(弱風からの風向の揺らぎを除く)
    cond &= before_ws >= min_before_ws
    # 欠測のため比較できなかった時刻(NaN)は条件を満たさない扱い
    cand = np.flatnonzero(cond.fillna(False).values)

    # --- 近接する候補を1事例にまとめる ---------------------------------------
    # 急変が続くと、1点ずれた時刻も次々に候補になるので、候補同士の間隔が
    # merge_gap 点以内なら同じ事例とみなし、最初の候補を開始時刻とする。
    groups, cur = [], []
    for i in cand:
        if cur and i - cur[-1] > merge_gap:
            groups.append(cur); cur = []
        cur.append(i)
    if cur: groups.append(cur)

    # --- 事例ごとの付随情報(気温変化・降水など)を計算 -------------------------
    rows = []
    t = df['temp']; p = df['rain']
    for g in groups:
        i = g[0]                       # 事例の開始点(最初の候補)
        T = df.index[i]
        # 気温変化 = 後30分の平均気温 - 前30分の平均気温
        tb = t.iloc[max(0, i-n):i].mean(); ta = t.iloc[i:i+n].mean()
        # 降水量の合計: 前60分(i-6〜i-1)と後60分(i〜i+5)。全て欠測なら NaN
        pb = p.iloc[max(0, i-6):i].sum(min_count=1); pa = p.iloc[i:i+6].sum(min_count=1)
        rows.append(dict(
            t=T,                                              # 急変の開始時刻
            before_dir=before_dir.iloc[i],                    # 前の平均風向(度)
            after_dir=after_dir.iloc[i],                      # 後の平均風向(度)
            dir_diff=angdiff(after_dir.iloc[i], before_dir.iloc[i]),   # 風向差(度)
            before_ws=r['ws'].shift(1).iloc[i],               # 前30分の平均風速
            after_ws=after_ws.iloc[i],                        # 後30分の平均風速
            dtemp=ta - tb,                                    # 気温変化(℃)
            rain_before=pb, rain_after=pa,                    # 前60分/後60分の降水量合計
            rain_any=bool((pb > 0) or (pa > 0)),              # 前後どちらかで降水あり
            n_cand=len(g)))                                   # まとめた候補の数
    return pd.DataFrame(rows)
