"""前線ラインの引き方(2026-12-23 ユーザーが採用)。前線形成の帯の真ん中を通る、等温線の形の線。
ユーザーの考え: 風の成分の値(1.0 m/s など)の線は、弱い風の向きのばらつきで位置が大きくずれるので、別の指標がいる → 前線形成の帯は「これまでで一番滑らかかつ適切な位置に置かれている」。

1. 気温 T と風 U・V を、幅 SIG(10 km)のガウスでならす(smooth)。
2. 前線形成(frontogenesis) FF = −(Tx² Ux + Tx Ty (Vx + Uy) + Ty² Vy)/|∇T| [℃/100 km/時]。風が等温線を押し縮めて温度傾度を強める速さ。向きの取り方によらず、弱い風ではほとんど0になる。
3. 帯の真ん中の気温 T* = 気温を、FF(正のところ)と幅 LG(50 km)のガウスの重みで平均したもの。場所ごとに決まる(前線に沿って気温が変わってもよいように)。
4. 前線ライン(lines) = T = T* の線のうち、FF が FMIN(0)より大きく(風が温度傾度を強める所。frontogenesis)、温度傾度(ならす前)がしきい値(上位20% = 13.0 ℃/100 km)以上の部分が L_MIN(50 km)以上続くところ。HOLE(20 km)までの途切れはつなぐ。GAP(20 km)以内に並ぶ部分は、長いほうの線だけを残す。
5. 熊谷が暖かい側に入る線(behind)は使わない(2026-12-23 ユーザーの希望。北や西の山すそに沿った、山と平野の気温差の線を減らすため)。線から見て熊谷が暖かい側にあり、しかも熊谷の気温が線の上の平均より高いとき。山に近い線を一律に除くと、強い南風が山すそまで届いた前線も消えるので、しない(b96880c:archive/4_condition_tests/scripts/kanto_mountain_foot_test.py)。
型(is_line)は線を引いたあとで決める。南 = 寒気側から暖気側へ南風成分が増える。東 = 東風成分が増え、暖かい側が東(∇T の向きの平均で、東向き成分が南北成分より大きい)。両方に当てはまる線もある。
以前の方法: 温度傾度の極大(TFP = 0)の線(kanto_grid.front_runs) → 風の成分 +1.0 m/s の等値線 → 等温線と風の等値線の真ん中(b96880c:archive/4_condition_tests/scripts/kanto_front_line_mid.py) → 今の方法(比較は同じフォルダの kanto_ff_line.py)。

延ばした線(ext): 前線ラインの両端から同じ T = T* の線をたどり、温度傾度が前線ラインと同じしきい値(上位20%)を下回るところ、または補間した範囲の端(ほぼ海岸)で止める(前線形成の強さは問わない。中央値 6.8 まで下げると、関東の中を長く回り込む線が出る)。温度傾度は5点(12.5 km)の中央値でならす。HOLE までの途切れはつなぐ。
線は STEP(2.5 km)おきの点(km 座標、kanto_grid の GX・GY と同じ原点)。"""
import numpy as np, contourpy
from scipy.interpolate import RegularGridInterpolator as RI
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
import kanto_grid as K
L_MIN, GAP, STEP, SIDE = 50, 20, 2.5, 30.0
SIG, HOLE = 10, 20      # ならす幅(ガウス、km) / 条件を外れても、この長さ(km)までの途切れはつなぐ
FMIN, LG = 0.0, 50      # 前線形成の下限(℃/100 km/時。これより大きい所。0 = 風が温度傾度を強める所。2026-12-28 に 1 から変更) / 帯の真ん中の気温を決める範囲の幅(ガウス、km)
AX = (K.GY[:, 0], K.GX[0])
KUMA = np.array([(139.38 - 140) * K.KX, (36.15 - 36) * K.KY])     # 熊谷(km 座標)


def resample(p, h=STEP):
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; q = np.linspace(0, s[-1], max(int(round(s[-1] / h)), 1) + 1)
    return np.c_[np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])]


def spans(on):
    e = np.flatnonzero(np.diff(np.r_[0, np.asarray(on).astype(int), 0])); return list(zip(e[::2], e[1::2]))


def length(p): return float(np.hypot(*np.diff(p, axis=0).T).sum()) if len(p) > 1 else 0.0


def is_line(r):
    """型の条件(線の辞書か、列を持つ表)。南 = 南風成分が暖気側へ増える / 東 = 東風成分が暖気側へ増え、暖気側が東"""
    return ((r['ty'] == '南') & (r['dv'] > 0)) | ((r['ty'] == '東') & (r['de'] > 0) & (r['nx'] > abs(r['ny'])))


class Field:
    """気温 F と風の成分 W の格子から、点での値を取り出す"""
    def __init__(o, F, W):
        fi = lambda a: RI(AX, a, bounds_error=False); G, _, nx, ny = K.gradients(F); wy, wx = np.gradient(W, K.DY, K.DX); o.F, o.W, o.T, o.G, o.nx, o.ny, o.wx, o.wy = F, W, fi(F), fi(G), fi(nx), fi(ny), fi(wx), fi(wy)

    def at(o, q):
        """点ごとの: 温度傾度、ならした温度傾度、暖かい側への単位ベクトル x・y、風の傾き a・b、風の強い側が暖かいか"""
        r = q[:, ::-1]; g, x, y, a, b = o.G(r), o.nx(r), o.ny(r), o.wx(r), o.wy(r); m = np.nan_to_num(g, nan=0.0); m = np.median(np.lib.stride_tricks.sliding_window_view(np.r_[[m[0]] * 2, m, [m[-1]] * 2], 5), axis=1); return g, m, x, y, a, b, x * a + y * b > 0


def contour(Z, v, lmin, f):
    """格子 Z の値 v の等値線(STEP おきの点)。閉じた線は、温度傾度が一番小さいところを端にする"""
    for p in contourpy.contour_generator(K.GX[0], K.GY[:, 0], np.ma.masked_invalid(Z)).lines(v):
        if length(p) < lmin: continue
        q = resample(p)
        if np.hypot(*(p[0] - p[-1])) < 1e-6: q = q[:-1]; i = int(np.argmin(np.nan_to_num(f.G(q[:, ::-1]), nan=-1))); q = np.r_[q[i:], q[:i]]
        yield q


def parts(q, on, loose, lmin):
    """on が lmin km 以上続く部分 (i, j) と、loose の範囲で両端へ延ばした部分 (c, d)。延ばした部分がつながるものは1本にまとめる"""
    R = [(i, j) for i, j in spans(on) if length(q[i:j]) >= lmin]; E = np.zeros(len(q), bool)
    for i, j in R:
        while i > 0 and loose[i - 1]: i -= 1
        while j < len(q) and loose[j]: j += 1
        E[i:j] = True
    return [(i, j, *next(e for e in spans(E) if e[0] <= i and j <= e[1])) for i, j in R]


def smooth(Z, sig):
    """格子 Z を、値のあるところだけで幅 sig km のガウスでならす。端では、値のある側へ寄らないよう平面からのずれをならす"""
    if not sig: return Z
    m = np.isfinite(Z); A = np.c_[np.ones(m.sum()), K.GX[m], K.GY[m]]; c = np.linalg.lstsq(A, Z[m], rcond=None)[0]; P = c[0] + c[1] * K.GX + c[2] * K.GY; g = lambda a: gaussian_filter(a, (sig / K.DY, sig / K.DX), mode='constant'); return np.where(m, P + g(np.where(m, Z - P, 0.0)) / np.maximum(g(m.astype(float)), 1e-9), np.nan)


def bridge(q, on):
    """on の間にある HOLE km 以下の途切れをつなぐ"""
    on = on.copy()
    for i, j in spans(~on):
        if 0 < i and j < len(q) and length(q[i - 1:j + 1]) <= HOLE: on[i:j] = True
    return on


def apart(q, seen, lmin):
    """線 q のうち、先に採った線 seen から GAP km 以上離れた部分(lmin km 以上)。採った部分は seen に加える"""
    on = np.ones(len(q), bool)
    for t in seen: on &= t.query(q)[0] >= GAP
    R = [(a, b) for a, b in spans(on) if length(q[a:b]) >= lmin]; seen += [cKDTree(q[a:b]) for a, b in R]; return R


def frontogenesis(T, V, U):
    """ならした気温 T と南風成分 V・西風成分 U の格子から、前線形成 [℃/100 km/時]"""
    g = lambda Z: np.gradient(Z, K.DY, K.DX); Ty, Tx = g(T); Uy, Ux = g(U); Vy, Vx = g(V); return -(Tx * Tx * Ux + Tx * Ty * (Vx + Uy) + Ty * Ty * Vy) / np.maximum(np.hypot(Tx, Ty), 1e-6) * 360


def band_center(T, H):
    """T − T*。T* = 前線形成 H の帯の真ん中の気温"""
    w = np.nan_to_num(np.clip(H, 0, None)); G = lambda A: gaussian_filter(A, (LG / K.DY, LG / K.DX), mode='constant'); return T - G(w * np.nan_to_num(T)) / np.maximum(G(w), 1e-9)


def behind(f, q, wn):
    """熊谷が線 q の暖かい側に入っているか(寒気側の代表の熊谷が寒気側にない線)。熊谷に一番近い線の点から見て暖かい側にあり、気温(補間した値)も線の上の平均より高い"""
    d = KUMA - q; i = int(np.argmin(np.hypot(*d.T))); return bool(d[i] @ wn[i] > 0 and f.T(KUMA[None, ::-1])[0] > np.nanmean(f.T(q[:, ::-1])))


def lines(F, V, U, thr, lmin=L_MIN, types='南東', check=True):
    """F = 気温、V = 南風成分、U = 西風成分(東風成分 = −U)の格子から、前線ラインのリスト(長い順)。thr は数か、数のリスト(リストなら r['k'] に番号)
      ty 型(types のうち当てはまるもの。両方なら '南東'。check=False なら、型の条件をかけずに型ごとに1つずつ返す) / xy 線の点 / len 長さ km / G 温度傾度の平均 / ff 前線形成の平均 / nx, ny 暖かい側を向く単位ベクトルの平均 / wn 線の点ごとの、線に直角で暖かい側を向く単位ベクトル
      dv, de = 寒気側から暖気側へ SIDE km 進む間の、南風成分・東風成分の増え方(ならした場の、線の上の傾きから)[m/s] / ext 延ばした線、extn その単位ベクトル"""
    o = []
    if np.isnan(F).all() or np.isnan(V).all(): return o
    T, Vs, Us = (smooth(Z, SIG) for Z in (F, V, U)); H = frontogenesis(T, Vs, Us); Z = band_center(T, H); f = Field(F, Z); fv, fu = Field(T, Vs), Field(T, -Us); h = RI(AX, H, bounds_error=False); P = []
    for p in contour(Z, 0.0, lmin, f):
        g, gm = f.at(p)[:2]; r = p[:, ::-1]; x, y = fv.nx(r), fv.ny(r); up = f.wx(r) * x + f.wy(r) * y > 0; d = np.gradient(p, axis=0); n = np.c_[-d[:, 1], d[:, 0]] / np.hypot(*d.T)[:, None]; n *= np.sign(np.nansum(n[:, 0] * x + n[:, 1] * y)); P.append((p, g, up & np.isfinite(gm), gm, n, up & (np.nan_to_num(h(r), nan=-9) > FMIN)))
    for k, th in enumerate(np.atleast_1d(thr)):
        C = sorted(((p[c:d], n[c:d], i - c, j - c) for p, g, up, gm, n, on in P for i, j, c, d in parts(p, bridge(p, on & (np.nan_to_num(g) >= th)), bridge(p, up & (gm >= th)), lmin)), key=lambda c: -length(c[0][c[2]:c[3]])); seen = []
        for ext, en, i, j in C:
            for a, b in apart(ext[i:j], seen, lmin):
                q = ext[i + a:i + b]
                if behind(f, q, en[i + a:i + b]): continue
                r = q[:, ::-1]; x, y = fv.nx(r), fv.ny(r); up = lambda e: float(np.nanmean(e.wx(r) * x + e.wy(r) * y)) * SIDE
                m = dict(k=k, xy=q, len=length(q), G=float(np.nanmean(f.G(r))), ff=float(np.nanmean(h(r))), nx=float(np.nanmean(x)), ny=float(np.nanmean(y)), wn=en[i + a:i + b], dv=up(fv), de=up(fu), lat=float(q[:, 1].mean() / K.KY + 36), lon=float(q[:, 0].mean() / K.KX + 140), ext=ext, extn=en, core=(i + a, i + b))
                if check: ty = ''.join(t for t in types if is_line(dict(m, ty=t))); o += [dict(m, ty=ty)] if ty else []
                else: o += [dict(m, ty=t) for t in types]
    return sorted(o, key=lambda m: -m['len'])


def ext_lines(L, gap=GAP):
    """前線ラインのリストから、延ばした線を重なりなく取り出す: [(型, 点, 単位ベクトル), …]。延ばした部分のうち、ほかの前線ラインか、先に取り出した線から gap km 以内のところは捨てる(二重に見えないように)"""
    o = []
    for m in L:
        i, j = m['core']; on = np.ones(len(m['ext']), bool)
        for q in [w['xy'] for w in L if w is not m] + [q for _, q, _ in o]: on &= cKDTree(q).query(m['ext'])[0] >= gap
        on[i:j] = True; c, d = next(e for e in spans(on) if e[0] <= i and j <= e[1]); o.append((m['ty'], m['ext'][c:d], m['extn'][c:d]))
    return o


def cells(p):
    """線の点が入る格子の番号"""
    return np.unique(np.round((p[:, 1] - K.GY[0, 0]) / K.DY).astype(int) * K.GX.shape[1] + np.round((p[:, 0] - K.GX[0, 0]) / K.DX).astype(int))
