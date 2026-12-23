"""前線ラインの引き方(2026-12-23 ユーザーが採用。「15 km先を見るのでなく、等値線に沿った形に。成分が似た者同士で線を引く」)。

海からの風の成分の +1.0 m/s の等値線を前線とし(南の型 = 南風成分、東の型 = 東風成分)、そのうち
  - 線の上の温度傾度がしきい値(上位20% = 13.0 ℃/100 km)以上
  - 風の強い側が暖かい(∇T·∇W > 0。W = 風の成分)
  - 東の型では、暖かい側が東(∇T の向きの平均で、東向き成分が南北成分より大きい)
を満たす部分が L_MIN(50 km)以上続くところを前線ラインとする。
南風成分 +1 m/s の等値線を使うのは岡 (2026) と同じ(0 m/s の線は領域内に多数できるため +1 とする)。岡は気温勾配のはっきりした線を目視で選ぶが、ここでは温度傾度で決まったとおりに残す。
以前は、温度傾度の極大(TFP = 0)の線を引き、暖気側15 km の風で条件をかけていた(kanto_grid.front_runs)。

延ばした線(ext): 前線ラインの両端から同じ等値線をたどり、温度傾度が G_STOP(11〜3月の中央値 6.8 ℃/100 km)を下回るか、風の強い側が暖かくなくなるところ、または補間した範囲の端(ほぼ海岸)で止める。温度傾度は5点(12.5 km)の中央値でならす。
線は STEP(2.5 km)おきの点(km 座標、kanto_grid の GX・GY と同じ原点)。"""
import numpy as np, contourpy
from scipy.interpolate import RegularGridInterpolator as RI
import kanto_grid as K
LEV, L_MIN, STEP, G_STOP, SIDE = 1.0, 50, 2.5, 6.8, 30.0
AX = (K.GY[:, 0], K.GX[0])


def resample(p, h=STEP):
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; q = np.linspace(0, s[-1], max(int(round(s[-1] / h)), 1) + 1)
    return np.c_[np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])]


def spans(on):
    e = np.flatnonzero(np.diff(np.r_[0, np.asarray(on).astype(int), 0])); return list(zip(e[::2], e[1::2]))


def length(p): return float(np.hypot(*np.diff(p, axis=0).T).sum()) if len(p) > 1 else 0.0


def is_line(r):
    """型ごとの向きの条件(線の辞書か、列を持つ表)。南の型は等値線の条件だけ"""
    return (r['ty'] == '南') | ((r['ty'] == '東') & (r['nx'] > abs(r['ny'])))


def lines(F, V, U, thr, lmin=L_MIN, types='南東', check=True):
    """F = 気温、V = 南風成分、U = 西風成分(東風成分 = −U)の格子から、前線ラインのリスト(長い順)。thr は数か、数のリスト(リストなら r['k'] に番号)
      ty 型 / xy 線の点 / len 長さ km / G 温度傾度の平均 / nx, ny 暖かい側を向く単位ベクトルの平均 / wn 線の点ごとの、風の強い側(= 暖かい側)を向く単位ベクトル
      dv, de = 寒気側から暖気側へ SIDE km 進む間の、南風成分・東風成分の増え方(線の上の傾きから)[m/s] / ext 延ばした線(つながった前線ラインどうしは同じ線)、extn その単位ベクトル、ek 延ばした線の番号"""
    o = []
    if np.isnan(F).all() or np.isnan(V).all(): return o
    G, _, nx, ny = K.gradients(F); fi = lambda a: RI(AX, a, bounds_error=False); g, a, b = fi(G), fi(nx), fi(ny); vy, vx = np.gradient(V, K.DY, K.DX); uy, ux = np.gradient(-U, K.DY, K.DX); vx, vy, ux, uy = map(fi, (vx, vy, ux, uy)); ek = 0
    for ty in types:
        W, wx, wy = (V, vx, vy) if ty == '南' else (-U, ux, uy)
        for p in contourpy.contour_generator(K.GX[0], K.GY[:, 0], np.ma.masked_invalid(W)).lines(LEV):
            if length(p) < lmin: continue
            q = resample(p)
            if np.hypot(*(p[0] - p[-1])) < 1e-6:                 # 閉じた線は、温度傾度が一番小さいところを端にする
                q = q[:-1]; i = int(np.argmin(np.nan_to_num(g(q[:, ::-1]), nan=-1))); q = np.r_[q[i:], q[:i]]
            r = q[:, ::-1]; gg, x, y, cx, cy = g(r), a(r), b(r), wx(r), wy(r); up = x * cx + y * cy > 0; h = np.hypot(cx, cy); wn = np.c_[cx / h, cy / h]
            gm = np.nan_to_num(gg, nan=0.0); pad = np.r_[[gm[0]] * 2, gm, [gm[-1]] * 2]; gm = np.median(np.lib.stride_tricks.sliding_window_view(pad, 5), axis=1); loose = up & (gm >= G_STOP)
            for k, th in enumerate(np.atleast_1d(thr)):
                R = [(i, j) for i, j in spans(up & (gg >= th)) if length(q[i:j]) >= lmin]; E = np.zeros(len(q), bool)
                for i, j in R:
                    i0, j0 = i, j
                    while i0 > 0 and loose[i0 - 1]: i0 -= 1
                    while j0 < len(q) and loose[j0]: j0 += 1
                    E[i0:j0] = True
                es = spans(E)
                for i, j in R:
                    n = next(z for z, (c, d) in enumerate(es) if c <= i and j <= d); c, d = es[n]; s = slice(i, j); f_ = lambda z: float(np.mean(z[s]))
                    m = dict(ty=ty, k=k, xy=q[s], len=length(q[s]), G=f_(gg), nx=f_(x), ny=f_(y), wn=wn[s], dv=float(np.nanmean(vx(r[s]) * x[s] + vy(r[s]) * y[s])) * SIDE, de=float(np.nanmean(ux(r[s]) * x[s] + uy(r[s]) * y[s])) * SIDE,
                             lat=float(q[s, 1].mean() / K.KY + 36), lon=float(q[s, 0].mean() / K.KX + 140), ext=q[c:d], extn=wn[c:d], ek=(ek, k, n))
                    if not check or is_line(m): o.append(m)
            ek += 1
    return sorted(o, key=lambda m: -m['len'])


def ext_lines(L):
    """前線ラインのリストから、延ばした線を重なりなく取り出す: [(型, 点, 単位ベクトル), …]"""
    return list({m['ek']: (m['ty'], m['ext'], m['extn']) for m in L}.values())


def cells(p):
    """線の点が入る格子の番号"""
    return np.unique(np.round((p[:, 1] - K.GY[0, 0]) / K.DY).astype(int) * K.GX.shape[1] + np.round((p[:, 0] - K.GX[0, 0]) / K.DX).astype(int))
