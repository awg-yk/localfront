"""風向急変の抽出。
条件: 急変前30分(3点)の平均風向と急変後30分(3点)の平均風向の差>=90°、
      急変後3点すべてが前の平均風向から90°以上、急変後30分の平均風速>=5 m/s。"""
import numpy as np, pandas as pd

def angdiff(a, b):
    return np.abs((a - b + 180) % 360 - 180)

def detect(df, min_diff=90, min_ws=5.0, n=3, merge_gap=6):
    th = np.deg2rad(df['wdir'].values); ws = df['ws'].values
    x, y = np.cos(th), np.sin(th)
    N = len(df)
    # 高速化のためrollingで代用
    s = pd.DataFrame({'x': x, 'y': y, 'ws': ws}, index=df.index)
    r = s.rolling(n, min_periods=n).mean()
    before_dir = np.rad2deg(np.arctan2(r['y'].shift(1), r['x'].shift(1))) % 360   # [i-n, i-1]
    after_dir = np.rad2deg(np.arctan2(r['y'].shift(-(n-1)), r['x'].shift(-(n-1)))) % 360  # [i, i+n-1]
    after_ws = r['ws'].shift(-(n-1))
    wd = df['wdir']
    cond = angdiff(after_dir, before_dir) >= min_diff
    for k in range(n):
        cond &= angdiff(wd.shift(-k), before_dir) >= min_diff
    cond &= after_ws >= min_ws
    cand = np.flatnonzero(cond.fillna(False).values)
    # 連続・近接する候補を1事例にまとめ、最初の時刻を急変開始とする
    groups, cur = [], []
    for i in cand:
        if cur and i - cur[-1] > merge_gap:
            groups.append(cur); cur = []
        cur.append(i)
    if cur: groups.append(cur)
    rows = []
    t = df['temp']; p = df['rain']
    for g in groups:
        i = g[0]
        T = df.index[i]
        tb = t.iloc[max(0, i-n):i].mean(); ta = t.iloc[i:i+n].mean()
        # 気温変化: 前30分平均 → 後30分平均、および前後1時間の範囲(後60分最大-前60分最小は使わず平均差)
        pb = p.iloc[max(0, i-6):i].sum(min_count=1); pa = p.iloc[i:i+6].sum(min_count=1)
        rows.append(dict(t=T, before_dir=before_dir.iloc[i], after_dir=after_dir.iloc[i],
                         dir_diff=angdiff(after_dir.iloc[i], before_dir.iloc[i]),
                         before_ws=r['ws'].shift(1).iloc[i], after_ws=after_ws.iloc[i],
                         dtemp=ta - tb, rain_before=pb, rain_after=pa,
                         rain_any=bool((pb > 0) or (pa > 0)), n_cand=len(g)))
    return pd.DataFrame(rows)
