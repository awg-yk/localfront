"""前線ラインの引き方(2026-12-23 ユーザーが採用)。等温線と、海からの風の等値線の、真ん中を通る線。
ユーザーの考え: 「成分が似た者同士で線を引く」「等温線と風の等値線のどちらかを大きく横切るのは、前線の引き方として雑」。

1. 目印の線(wind_lines): 海からの風の成分 W(南の型 = 南風成分、東の型 = 東風成分)の +1.0 m/s の等値線のうち、温度傾度がしきい値(上位20% = 13.0 ℃/100 km)以上で、風の強い側が暖かい部分が L_BASE(30 km)以上続くところ。
   南風成分 +1 m/s の等値線を使うのは岡 (2026) と同じ(0 m/s の線は領域内に多数できるため +1 とする)。
2. 前線の真ん中の気温 T0 = 目印の線から寒気側と暖気側へ T_SIDE(20 km)離れたところの気温の平均。気温の傾き gT、風の傾き gW は目印の線の上の平均。
   Q = WT × (T − T0)/gT + (1 − WT) × (W − 1.0)/gW とする(WT = 0.5)。第1項は T0 の等温線からの距離、第2項は風の等値線からの距離(どちらも km、暖気側が正)なので、Q = 0 の線は2本の真ん中を通る。
   T と W は、幅 SIG(10 km)のガウスでならしてから使う(1地点だけの風や気温のこぶに引っ張られないように。2009-12-30 20時の所沢の例。ユーザーの指摘)。
3. 前線ライン(lines) = Q = 0 の線のうち、温度傾度(ならす前)がしきい値以上、風の強い側が暖かい(ならした場で ∇T·∇W > 0)、目印の線(延ばした部分を含む)から NEAR(30 km)以内、の部分が L_MIN(50 km)以上続くところ。HOLE(20 km)までの途切れはつなぐ。東の型では、暖かい側が東(∇T の向きの平均で、東向き成分が南北成分より大きい)。
   別の目印から引いた線と GAP(20 km)以内に並ぶ部分は、長いほうの線だけを残す。
T0 の裏づけ: 等温線の帯ごとの風向のそろい方(ユーザーの考え)は、T0 より寒い側で約0.3、T0 + 2℃ より暖かい側で約0.9。風向から決めた境目の気温と T0 の差の中央値は 0.0℃(archive/4_condition_tests/scripts/kanto_isotherm_wind_dir.py)。
以前の方法: 温度傾度の極大(TFP = 0)の線(kanto_grid.front_runs。気温だけに沿い、風を横切る) → 風の +1.0 m/s の等値線(wind_lines の50 km 以上。風だけに沿い、気温を横切る) → 今の方法。

延ばした線(ext): 前線ラインの両端から同じ Q = 0 の線をたどり、温度傾度が G_STOP(11〜3月の中央値 6.8 ℃/100 km)を下回るか、風の強い側が暖かくなくなるか、目印の線から離れるところ、または補間した範囲の端(ほぼ海岸)で止める。温度傾度は5点(12.5 km)の中央値でならす。ここでも HOLE までの途切れはつなぐ。
線は STEP(2.5 km)おきの点(km 座標、kanto_grid の GX・GY と同じ原点)。"""
import numpy as np, contourpy
from scipy.interpolate import RegularGridInterpolator as RI
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
import kanto_grid as K
LEV, L_BASE, L_MIN, NEAR, GAP, STEP, G_STOP, SIDE = 1.0, 30, 50, 30, 20, 2.5, 6.8, 30.0
WT, T_SIDE, SIG, HOLE = 0.5, 20, 10, 20   # 気温の比重(0.5 = 等温線と風の等値線の真ん中、1 = 等温線だけ) / T0 を、目印の線から両側へ T_SIDE km の気温の平均にする(0 = 線の上の平均) / Q をならす幅(ガウス、km。0 = ならさない) / 条件を外れても、この長さ(km)までの途切れはつなぐ
AX = (K.GY[:, 0], K.GX[0])


def resample(p, h=STEP):
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; q = np.linspace(0, s[-1], max(int(round(s[-1] / h)), 1) + 1)
    return np.c_[np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])]


def spans(on):
    e = np.flatnonzero(np.diff(np.r_[0, np.asarray(on).astype(int), 0])); return list(zip(e[::2], e[1::2]))


def length(p): return float(np.hypot(*np.diff(p, axis=0).T).sum()) if len(p) > 1 else 0.0


def is_line(r):
    """型ごとの向きの条件(線の辞書か、列を持つ表)。南の型は線の引き方の条件だけ"""
    return (r['ty'] == '南') | ((r['ty'] == '東') & (r['nx'] > abs(r['ny'])))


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


def wind_lines(f, thr, lmin=L_BASE):
    """目印の線: [(線の点, 延ばした線の点), …]"""
    o = []
    for q in contour(f.W, LEV, lmin, f):
        g, gm, *_, up = f.at(q); o += [(q[i:j], q[c:d]) for i, j, c, d in parts(q, up & (g >= thr), up & (gm >= G_STOP), lmin)]
    return o


def smooth(Z, sig):
    """格子 Z を、値のあるところだけで幅 sig km のガウスでならす。端では、値のある側へ寄らないよう平面からのずれをならす"""
    if not sig: return Z
    m = np.isfinite(Z); A = np.c_[np.ones(m.sum()), K.GX[m], K.GY[m]]; c = np.linalg.lstsq(A, Z[m], rcond=None)[0]; P = c[0] + c[1] * K.GX + c[2] * K.GY; g = lambda a: gaussian_filter(a, (sig / K.DY, sig / K.DX), mode='constant'); return np.where(m, P + g(np.where(m, Z - P, 0.0)) / np.maximum(g(m.astype(float)), 1e-9), np.nan)


def base_temp(f, q):
    """目印の線 q の等温線の気温 T0"""
    if not T_SIDE: return np.nanmean(f.T(q[:, ::-1]))
    r = q[:, ::-1]; n = np.c_[f.nx(r), f.ny(r)]; return np.nanmean([np.nanmean(f.T((q + s * T_SIDE * n)[:, ::-1])) for s in (-1, 1)])


def bridge(q, on):
    """on の間にある HOLE km 以下の途切れをつなぐ"""
    on = on.copy()
    for i, j in spans(~on):
        if 0 < i and j < len(q) and length(q[i - 1:j + 1]) <= HOLE: on[i:j] = True
    return on


def middle(f, base, thr, lmin):
    """目印の線 base から、等温線と風の等値線の真ん中の線: [(点, 延ばした点, 延ばした点での単位ベクトル), …]。単位ベクトルは線に直角で暖かく風の強い側を向く"""
    q, ext = base; r = q[:, ::-1]; gT = np.nanmean(f.G(r)) / 100; gW = np.nanmean(np.hypot(f.wx(r), f.wy(r))); tr = cKDTree(ext); o = []
    if not hasattr(f, 'sm'): f.sm = Field(smooth(f.F, SIG), smooth(f.W, SIG)) if SIG else f          # ならした場(線の位置と、向きが合うかの判定に使う)
    Q = WT * (f.sm.F - base_temp(f, q)) / gT + (1 - WT) * (f.sm.W - LEV) / gW; gy, gx = (RI(AX, a, bounds_error=False) for a in np.gradient(Q, K.DY, K.DX))
    for p in contour(Q, 0.0, lmin, f):
        g, gm = f.at(p)[:2]; up = f.sm.at(p)[-1] & (tr.query(p)[0] <= NEAR); d = np.gradient(p, axis=0); n = np.c_[-d[:, 1], d[:, 0]] / np.hypot(*d.T)[:, None]; n *= np.sign(np.nansum(n[:, 0] * gx(p[:, ::-1]) + n[:, 1] * gy(p[:, ::-1])))
        o += [(p[i:j], p[c:d], n[c:d], (i - c, j - c)) for i, j, c, d in parts(p, bridge(p, up & (g >= thr)), bridge(p, up & (gm >= G_STOP)), lmin)]
    return o


def apart(q, seen, lmin):
    """線 q のうち、先に採った線 seen から GAP km 以上離れた部分(lmin km 以上)。採った部分は seen に加える"""
    on = np.ones(len(q), bool)
    for t in seen: on &= t.query(q)[0] >= GAP
    R = [(a, b) for a, b in spans(on) if length(q[a:b]) >= lmin]; seen += [cKDTree(q[a:b]) for a, b in R]; return R


def lines(F, V, U, thr, lmin=L_MIN, types='南東', check=True):
    """F = 気温、V = 南風成分、U = 西風成分(東風成分 = −U)の格子から、前線ラインのリスト(長い順)。thr は数か、数のリスト(リストなら r['k'] に番号)
      ty 型 / xy 線の点 / len 長さ km / G 温度傾度の平均 / nx, ny 暖かい側を向く単位ベクトルの平均 / wn 線の点ごとの、線に直角で暖かい側を向く単位ベクトル
      dv, de = 寒気側から暖気側へ SIDE km 進む間の、南風成分・東風成分の増え方(線の上の傾きから)[m/s] / ext 延ばした線、extn その単位ベクトル"""
    o = []
    if np.isnan(F).all() or np.isnan(V).all(): return o
    fv, fu = Field(F, V), Field(F, -U)
    for ty in types:
        f = fv if ty == '南' else fu
        for k, th in enumerate(np.atleast_1d(thr)):
            C = sorted((c for b in wind_lines(f, th) for c in middle(f, b, th, lmin)), key=lambda c: -length(c[0])); seen = []
            P = [(q0[a:b], ext, en, (i + a, i + b)) for q0, ext, en, (i, j) in C for a, b in apart(q0, seen, lmin)]
            for q, ext, en, (i, j) in P:
                r = q[:, ::-1]; x, y = f.nx(r), f.ny(r); up = lambda h: float(np.nanmean(h.wx(r) * x + h.wy(r) * y)) * SIDE
                m = dict(ty=ty, k=k, xy=q, len=length(q), G=float(np.nanmean(f.G(r))), nx=float(np.nanmean(x)), ny=float(np.nanmean(y)), wn=en[i:j], dv=up(fv), de=up(fu), lat=float(q[:, 1].mean() / K.KY + 36), lon=float(q[:, 0].mean() / K.KX + 140), ext=ext, extn=en, core=(i, j))
                if not check or is_line(m): o.append(m)
    return sorted(o, key=lambda m: -m['len'])


def ext_lines(L, gap=GAP):
    """前線ラインのリストから、延ばした線を重なりなく取り出す: [(型, 点, 単位ベクトル), …]。延ばした部分のうち、同じ型のほかの前線ラインか、先に取り出した線から gap km 以内のところは捨てる(二重に見えないように)"""
    o = []
    for m in L:
        i, j = m['core']; on = np.ones(len(m['ext']), bool)
        for q in [w['xy'] for w in L if w is not m and w['ty'] == m['ty']] + [q for ty, q, _ in o if ty == m['ty']]: on &= cKDTree(q).query(m['ext'])[0] >= gap
        on[i:j] = True; c, d = next(e for e in spans(on) if e[0] <= i and j <= e[1]); o.append((m['ty'], m['ext'][c:d], m['extn'][c:d]))
    return o


def cells(p):
    """線の点が入る格子の番号"""
    return np.unique(np.round((p[:, 1] - K.GY[0, 0]) / K.DY).astype(int) * K.GX.shape[1] + np.round((p[:, 0] - K.GX[0, 0]) / K.DX).astype(int))
