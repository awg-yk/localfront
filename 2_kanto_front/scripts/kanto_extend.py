"""前線ライン(黒線)を、海岸から海岸の方向へ延ばした線を求める。

考え方: 前線を「暖かい空気と冷たい空気の境目」とみなし、黒線の上の平均気温と同じ気温の線(等温線)を前線全体とする。
  1. 黒線の上の平均気温 Tf を求め、補間した気温の Tf の等温線を引く。
  2. 等温線のうち、黒線の点の半分以上が 10 km 以内にあるものを選ぶ(黒線に沿う等温線)。
  3. 等温線の上で黒線に近い部分(10 km以内)から両側へたどり、温度傾度が G_STOP(11〜3月の全格子・全時刻の中央値、
     6.8 ℃/100 km)を下回ったところで止める(温度差がなくなったところで前線が終わる)。
     温度傾度は等温線に沿って3点の中央値でならす(1点だけの落ち込みで止まらないように)。
     補間した範囲の端(ほぼ海岸)に着いたら、そこで終わる。
"""
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree
import kanto_grid as K

G_STOP = 6.8
NEAR = 10.0


def _contour(F, level):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig = plt.figure(); cs = fig.add_subplot(111).contour(K.GX, K.GY, F, levels=[level]); segs = cs.allsegs[0]; plt.close(fig)
    return [np.asarray(s) for s in segs if len(s) >= 3]


def extend(F, G, run, g_stop=G_STOP):
    """run(front_runs の1本)を延ばした線(km座標の点列)を返す。見つからなければ None。"""
    ax = (K.GY[:, 0], K.GX[0])
    TI = RegularGridInterpolator(ax, F, bounds_error=False, fill_value=np.nan)
    GI = RegularGridInterpolator(ax, G, bounds_error=False, fill_value=np.nan)
    p = run['xy']; tf = float(np.nanmean(TI(p[:, ::-1])))
    if not np.isfinite(tf): return None
    best = None
    for s in _contour(F, tf):
        d, _ = cKDTree(s).query(p); fr = (d <= NEAR).mean()
        if fr >= .5 and (best is None or fr > best[0]): best = (fr, s)
    if best is None: return None
    s = best[1]
    near = cKDTree(p).query(s)[0] <= NEAR
    idx = np.where(near)[0]
    g = GI(s[:, ::-1]); g = np.where(np.isfinite(g), g, 0.0)
    gm = np.array([np.median(g[max(0, i - 1):i + 2]) for i in range(len(g))])
    i0, i1 = idx.min(), idx.max()
    while i0 > 0 and gm[i0 - 1] >= g_stop: i0 -= 1
    while i1 < len(s) - 1 and gm[i1 + 1] >= g_stop: i1 += 1
    return s[i0:i1 + 1]
