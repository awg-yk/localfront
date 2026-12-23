"""関東平野の地点データ(時別値)を格子に補間し、温度傾度と熱的前線パラメータ(TFP)で前線を客観的に検出する。

【格子】経度139.0〜141.0°、緯度34.9〜37.2°、0.05°間隔(約4.5 km × 5.6 km)。
  補間: 60地点(標高200 m以下)の値を、薄板スプライン(scipy RBFInterpolator, thin_plate_spline)で補間する。
        SMOOTH で観測のばらつきをならす。観測点の凸包の外と、最寄りの観測点から NEAR_KM より遠い格子は使わない(NaN)。
【温度傾度】G = |∇T| [℃/100 km]
【熱的前線パラメータ】TFP = -∇|∇T| · (∇T/|∇T|)   (Renard and Clarke 1965)
  TFP = 0 の線は、温度傾度の向きに沿って G が極大(または極小)になる位置。G >= G_THR の部分だけ使うので、
  前線ラインは G が最大の所(等温線が一番混んでいる所 = 前線帯の中心)になる。
【前線のライン】TFP = 0 の線のうち、G >= G_THR の部分が L_MIN km 以上連続しているもの。
【風のシアー】ラインの各点から、温度傾度の向き(暖気側)と逆向き(寒気側)に SHEAR_KM 離れた点で南風成分 Vs を求め、
  Δv = Vs(暖気側) - Vs(寒気側) を出す(正なら、暖気側が南風寄り・寒気側が北風寄り)。
G_THR は、冬(12〜2月)の全時刻・全格子の G の分布の上位から決める(目視には合わせない)。
"""
import math
import numpy as np, pandas as pd
from scipy.interpolate import RBFInterpolator, RegularGridInterpolator
from scipy.spatial import Delaunay, cKDTree

LON = np.round(np.arange(139.0, 141.0001, 0.05), 3)
LAT = np.round(np.arange(34.9, 37.2001, 0.05), 3)
KX = 111.2 * math.cos(math.radians(36)); KY = 111.2
DX = 0.05 * KX; DY = 0.05 * KY
SMOOTH = 2.0; NEAR_KM = 30.0
GX, GY = np.meshgrid((LON - 140) * KX, (LAT - 36) * KY)      # 格子の位置 [km]


def station_xy(S, names):
    return np.array([[(S[n][1] - 140) * KX, (S[n][0] - 36) * KY] for n in names])


def make_mask(xy):
    """凸包の内側かつ最寄り地点から NEAR_KM 以内の格子 = True。"""
    pts = np.c_[GX.ravel(), GY.ravel()]
    inside = Delaunay(xy).find_simplex(pts) >= 0
    d, _ = cKDTree(xy).query(pts)
    return (inside & (d <= NEAR_KM)).reshape(GX.shape)


def interp(xy, val, mask, smooth=SMOOTH):
    ok = np.isfinite(val)
    out = np.full(GX.shape, np.nan)
    if ok.sum() < 20:
        return out
    f = RBFInterpolator(xy[ok], val[ok], kernel='thin_plate_spline', smoothing=smooth)
    out[mask] = f(np.c_[GX[mask], GY[mask]])
    return out


def gradients(T):
    """G [℃/100 km]、TFP、∇T の単位ベクトル(暖気側を向く)を返す。"""
    dTdy, dTdx = np.gradient(T, DY, DX)
    G = np.hypot(dTdx, dTdy)
    nx = dTdx / np.where(G > 0, G, np.nan); ny = dTdy / np.where(G > 0, G, np.nan)
    dGdy, dGdx = np.gradient(G, DY, DX)
    TFP = -(dGdx * nx + dGdy * ny)
    return G * 100, TFP, nx, ny


WIND_MIN = 1.5    # 風の条件 [m/s]: 暖かい側(線から15 km)の風の、南風成分(南の型)か東風成分(東の型)が これ以上


def south_line(r):
    """南の型の線: 暖かい側の南風成分の平均 wv ≥ 1.5 m/s。r は線の辞書か、列を持つ表"""
    return r['wv'] >= WIND_MIN


def east_line(r):
    """東の型の線: 暖かい側の東風成分の平均(−wu)≥ 1.5 m/s で、暖かい側が東(法線 nx, ny の東向き成分が南北成分より大きい)"""
    return (-r['wu'] >= WIND_MIN) & (r['nx'] > abs(r['ny']))


def wind_ok(r):
    """風の条件(2026-12-23 から): 南の型か東の型の線。関東では南と東が海なので「暖かい側に、海からの風が吹き込んでいる」という意味。
    暖かい側だけを見るのはユーザーの提案(寒い側は弱風で、差のほとんどは暖かい側の風で決まる)。風の成分の等値線を地図に引けば、そのまま確かめられる。
    以前は両側の差 dv ≥ 2 または de ≥ 2 で、東西向きの線(冬の夜の東京湾付近など)が、南側が北風でも東風成分の差だけで通っていた。"""
    return bool(south_line(r) or east_line(r))


def front_runs(G, TFP, nx, ny, Vs, g_thr, l_min, U=None):
    """TFP=0 の線のうち G>=g_thr が l_min km 以上続く部分(ライン)のリストを返す。
    dv = 南風成分の差(暖かい側 − 冷たい側)の線に沿った平均 [m/s]。
    U(西風成分 u の格子、u = −ws·sin(wd))を渡すと、de と風のベクトルで見た量も返す:
      de    = 東風成分の差(暖かい側 − 冷たい側)= cu − wu [m/s](東風成分 = −u)。風の条件(wind_ok)に使う。
      conv  = 線に直角な向きの収束 [m/s]。暖かい側の風の「冷たい側へ向かう成分」と、冷たい側の風の「暖かい側へ向かう成分」の和。
              = -(V暖 - V冷)·n(n = 暖かい側を向く単位ベクトル)。線が東西向きで暖かい側が南なら、今の dv と同じになる。
      vec   = 両側の風のベクトルの差の大きさ |V暖 - V冷| の平均 [m/s]
      ang   = 両側の風向の違い [度、0〜180]。両側とも 0.5 m/s 以上の点の中央値(そういう点が半分未満なら NaN)
      along = 線に沿った向きの風の差 (V暖 - V冷)·t [m/s](t = n を左に90°回した向き)
      wu, wv, cu, cv = 暖かい側・冷たい側の平均の風(東風成分 u、南風成分 v)[m/s]"""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    if np.isnan(TFP).all():
        return []
    fig = plt.figure(); ax = fig.add_subplot(111)
    cs = ax.contour(GX, GY, np.where(np.isfinite(TFP), TFP, np.nan), levels=[0.0])
    segs = cs.allsegs[0]; plt.close(fig)
    gi = RegularGridInterpolator((GY[:, 0], GX[0]), np.nan_to_num(G, nan=-1), bounds_error=False, fill_value=-1)
    vi = RegularGridInterpolator((GY[:, 0], GX[0]), np.nan_to_num(Vs, nan=np.nan), bounds_error=False, fill_value=np.nan)
    nxi = RegularGridInterpolator((GY[:, 0], GX[0]), np.nan_to_num(nx), bounds_error=False, fill_value=0)
    nyi = RegularGridInterpolator((GY[:, 0], GX[0]), np.nan_to_num(ny), bounds_error=False, fill_value=0)
    ui = RegularGridInterpolator((GY[:, 0], GX[0]), U, bounds_error=False, fill_value=np.nan) if U is not None else None
    runs = []
    for v in segs:
        v = np.asarray(v)
        if len(v) < 2: continue
        g = gi(v[:, ::-1]); on = g >= g_thr
        i = 0
        while i < len(v):
            if not on[i]: i += 1; continue
            j = i
            while j + 1 < len(v) and on[j + 1]: j += 1
            p = v[i:j + 1]
            L = float(np.sum(np.hypot(*np.diff(p, axis=0).T))) if len(p) > 1 else 0.0
            if L >= l_min:
                n = np.c_[nxi(p[:, ::-1]), nyi(p[:, ::-1])]
                w = vi((p + 15 * n)[:, ::-1]); c = vi((p - 15 * n)[:, ::-1])
                r = dict(len_km=L, G_mean=float(np.mean(g[i:j + 1])), dv=float(np.nanmean(w - c)),
                         lat=float(np.mean(p[:, 1]) / KY + 36), lon=float(np.mean(p[:, 0]) / KX + 140), xy=p, wv=float(np.nanmean(w)), nx=float(np.mean(n[:, 0])), ny=float(np.mean(n[:, 1])))
                if U is not None:
                    du = (ui((p + 15 * n)[:, ::-1]), ui((p - 15 * n)[:, ::-1]))       # 西風成分 u(暖かい側、冷たい側)。東風成分は −u
                    wu, cu = du; dU, dV = wu - cu, w - c
                    r['de'] = float(np.nanmean(cu - wu))
                    r['conv'] = float(np.nanmean(-(dU * n[:, 0] + dV * n[:, 1])))
                    r['vec'] = float(np.nanmean(np.hypot(dU, dV)))
                    r['along'] = float(np.nanmean(dU * -n[:, 1] + dV * n[:, 0]))
                    sw, sc = np.hypot(wu, w), np.hypot(cu, c); ok = (sw >= 0.5) & (sc >= 0.5)
                    cosang = (wu * cu + w * c) / np.where(ok, sw * sc, np.nan)
                    r['ang'] = float(np.nanmedian(np.degrees(np.arccos(np.clip(cosang, -1, 1))))) if ok.mean() >= 0.5 else float('nan')
                    r['wu'], r['wv'], r['cu'], r['cv'] = (float(np.nanmean(x)) for x in (wu, w, cu, c))   # 両側の平均の風(東風成分・南風成分)
                runs.append(r)
            i = j + 1
    return sorted(runs, key=lambda r: -r['len_km'])
