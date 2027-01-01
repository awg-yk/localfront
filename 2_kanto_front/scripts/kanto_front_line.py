"""前線ライン(不連続線)の引き方。1時刻に1本。**風の境目が20 km以内に並んでいる等温線のうち、温度傾度の合計(線に沿った平均 × 長さ)が一番大きいもの**(2026-12-30 ユーザーが採用。平均だけで選ぶと、傾度の大きい所だけを通る短い線が優先され、前線の途中で切れることがあった(explain_mean_or_sum.py)。前線形成関数は使わない)。

1. 気温 T と風の南風成分・東風成分を、幅 SIG(10 km)のガウスでならす(smooth)。
2. T の等温線を STEP_T(0.5 ℃)おきに引く。点ごとに、線に直角な断面の寒気側・暖気側それぞれ SIDE_W(20 km = アメダスの間隔とほぼ同じ)の中に風の境目があるかを見る。風の境目 = 南風成分か東風成分が、寒気側の W_LV(1 m/s)未満から暖気側の W_LV 以上に変わる所(border)。南風と東風は別々に調べる(型 ty = 南・東)。暖気側が海からの風の来る側を向く部分だけを使う(南風の境目なら南寄り、東風の境目なら東寄り。seaward)。
3. 風の境目が並ぶ部分を候補にする。HOLE(20 km)までの途切れはつなぐ(candidates)。長さの条件はない(2027-01-01 から。それまで50 km 以上。事例は地点の観測だけで選び(kanto_pair_count.py)、線は位置を描く道具として使う。L_SEG = 10 km より短い切れ端だけは、向きが決まらないので使わない)。
4. 熊谷が暖かい側に入る線(behind)は候補にしない(2026-12-23 ユーザーの希望。北や西の山すそに沿った、山と平野の気温差の線を減らすため)。線から見て熊谷が暖かい側にあり、しかも熊谷の気温が線の上の平均より高いとき。
5. 1時刻だけなら、候補のうち、温度傾度の合計 = 線に沿った平均 G × 長さ(total)が一番大きい1本を前線ラインにする(lines。温度傾度は、ならす前の気温の値)。
   事例では、続く時刻(1時間の途切れは可)の線の離れ(線の点から前の線の点までの距離の中央値)を JUMP(20 km)以内とし、その中で合計の和が一番大きくなる線のつながりを選ぶ(chain)。
   選んだ線は profile_runs.csv.gz(kanto_profile_runs.py)に書いてあり、ほかの計算は picks で読んで lines(…, pick=) に渡す(その温度の等温線だけを引き直す)。線は等温線そのもので、動かさない。
風の境目の 1 m/s は、岡(2026)の「南北成分 +1 m/s」と同じ値。比べ: kanto_simple_rule_test.py(「並ぶ20km」)。
以前の方法: 温度傾度の極大(TFP = 0)の線(kanto_grid.front_runs) → 風の成分 +1.0 m/s の等値線 → 帯の真ん中の気温の線(band_lines。2026-12-23〜28) → 前線形成関数の合計が一番大きい等温線を、±10 km の中の重心へ寄せた線(f_lines。12-28〜30。FF ≥ FMIN の部分が50 km以上) → 今の方法。以前の方法と比べた試しのスクリプト(*_test.py、explain_*.py)の「今の線」は f_lines のこと。そのまま動かすには d809633 のこのファイルを使う。
線は STEP(2.5 km)おきの点(km 座標、kanto_grid の GX・GY と同じ原点)。"""
import numpy as np, contourpy
from scipy.interpolate import RegularGridInterpolator as RI
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree
import kanto_grid as K
L_MIN, GAP, STEP, SIDE = 50, 20, 2.5, 30.0     # L_MIN は以前の方法(f_lines・band_lines)だけで使う
L_SEG = 10              # 線の候補にする部分の最短(km)。気温と風をならす幅と同じ。切れ端を除くだけで、事例を選ぶ条件ではない
JUMP = 20.0             # 続く時刻の線の離れの上限(km)
SIG, HOLE = 10, 20      # ならす幅(ガウス、km) / 条件を外れても、この長さ(km)までの途切れはつなぐ
RANGE = 10.0            # (以前の方法)選んだ等温線を、前線形成関数の重心へ寄せるときの、線を横切る方向の範囲(片側、km)
STEP_T = 0.5            # 等温線を調べる間隔(℃)
FMIN, LG = 1.0, 50      # (以前の方法)前線形成関数の下限(℃/100 km/時。これ以上の所に線を引く。小さい所は両側の気温差が小さく、沿岸前線の定義 約5〜10 ℃/10 km に合わないため。5 ℃以上の組の95%は1以上の所にある(explain_f_vs_dt.py)。2026-12-28 に一度 0 にし、12-29 に戻した) / band_lines(以前の方法)の、帯の真ん中の気温を決める範囲の幅(ガウス、km)
AX = (K.GY[:, 0], K.GX[0])
W_LV, SIDE_W = 1.0, 20  # 風の境目とする風の成分(m/s) / 等温線から風の境目を探す範囲(片側、km)
KUMA = np.array([(139.38 - 140) * K.KX, (36.15 - 36) * K.KY])     # 熊谷(km 座標)


def resample(p, h=STEP):
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; q = np.linspace(0, s[-1], max(int(round(s[-1] / h)), 1) + 1)
    return np.c_[np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])]


def spans(on):
    e = np.flatnonzero(np.diff(np.r_[0, np.asarray(on).astype(int), 0])); return list(zip(e[::2], e[1::2]))


def length(p): return float(np.hypot(*np.diff(p, axis=0).T).sum()) if len(p) > 1 else 0.0


def is_line(r):
    """以前の方法(f_lines)の型の条件(線の辞書か、列を持つ表)。南 = 南風成分が暖気側へ増える / 東 = 東風成分が暖気側へ増え、暖気側が東"""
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


def prepare(F, V, U):
    """ならした気温 T、前線形成関数 H、点での値の取り出し(f = 気温と気温の傾き、fv・fu = 南風・東風成分、h = 前線形成関数)"""
    T, Vs, Us = (smooth(Z, SIG) for Z in (F, V, U)); H = frontogenesis(T, Vs, Us); return dict(T=T, H=H, f=Field(F, T), fv=Field(T, Vs), fu=Field(T, -Us), h=RI(AX, H, bounds_error=False))


def trace(p_, Z, thr, lmin, types, check, c=np.nan):
    """格子 Z = 0 の線のうち、前線形成関数 ≥ FMIN で温度傾度 thr 以上の部分が lmin km 以上続くところ(長い順)。c = 等温線の温度(記録するだけ)"""
    f, fv, fu, h = (p_[k] for k in ('f', 'fv', 'fu', 'h')); fz = f if c == c else Field(f.F, Z); P, o = [], []
    for p in contour(Z, 0.0, lmin, fz):
        g, gm = fz.at(p)[:2]; r = p[:, ::-1]; x, y = fv.nx(r), fv.ny(r); up = fz.wx(r) * x + fz.wy(r) * y > 0; d = np.gradient(p, axis=0); n = np.c_[-d[:, 1], d[:, 0]] / np.hypot(*d.T)[:, None]; n *= np.sign(np.nansum(n[:, 0] * x + n[:, 1] * y)); P.append((p, g, up & np.isfinite(gm), gm, n, up & (np.nan_to_num(h(r), nan=-9) >= FMIN)))
    C = sorted(((p[c_:d], n[c_:d], i - c_, j - c_) for p, g, up, gm, n, on in P for i, j, c_, d in parts(p, bridge(p, on & (np.nan_to_num(g) >= thr)), bridge(p, on & (gm >= thr)), lmin)), key=lambda q: -length(q[0][q[2]:q[3]])); seen = []
    for ext, en, i, j in C:
        for a, b in apart(ext[i:j], seen, lmin):
            q = ext[i + a:i + b]
            if behind(f, q, en[i + a:i + b]): continue
            r = q[:, ::-1]; x, y = fv.nx(r), fv.ny(r); up = lambda e: float(np.nanmean(e.wx(r) * x + e.wy(r) * y)) * SIDE
            m = dict(k=0, c=c, xy=q, len=length(q), G=float(np.nanmean(f.G(r))), ff=float(np.nanmean(h(r))), nx=float(np.nanmean(x)), ny=float(np.nanmean(y)), wn=en[i + a:i + b], dv=up(fv), de=up(fu), lat=float(q[:, 1].mean() / K.KY + 36), lon=float(q[:, 0].mean() / K.KX + 140), ext=ext, extn=en, core=(i + a, i + b))
            if check: ty = ''.join(t for t in types if is_line(dict(m, ty=t))); o += [dict(m, ty=ty)] if ty else []
            else: o += [dict(m, ty=t) for t in types]
    return sorted(o, key=lambda m: -m['len'])


def border(q, n, I):
    """線 q の点ごとに、線に直角(n = 暖かい側)な断面の ±SIDE_W km の中に、風の成分 I が W_LV 未満から W_LV 以上に変わる所があるか"""
    s = np.arange(-SIDE_W, SIDE_W + .1, 1.0); w = I((q[:, None] + s[None, :, None] * n[:, None]).reshape(-1, 2)[:, ::-1]).reshape(len(q), -1) - W_LV; return ((w[:, :-1] < 0) & (w[:, 1:] >= 0)).any(1)


def seaward(n, ty):
    """線の点ごとに、暖かい側(単位ベクトル n)が、海からの風の来る側を向いているか。南風の境目(ty = 南)なら南寄り、東風の境目(東)なら東寄り。等温線が内陸の冷気や東京湾の周りを U の字に回り込む部分を使わないため(2026-12-31、ユーザーが採用。explain_warm_side.py)"""
    return n[:, 1] < 0 if ty == '南' else n[:, 0] > 0


def candidates(p_, lmin=L_SEG, types='南東', temps=None):
    """等温線(STEP_T ℃おき。temps = 調べる温度)のうち、風の境目が並ぶ部分 = 前線ラインの候補すべて。p_ = prepare の結果"""
    T, f, fv, fu = (p_[k] for k in ('T', 'f', 'fv', 'fu')); o = []; W = {t: RI(AX, e.W, bounds_error=False) for t, e in (('南', fv), ('東', fu)) if t in types}
    for c in np.arange(np.ceil(np.nanmin(T) / STEP_T) * STEP_T, np.nanmax(T), STEP_T) if temps is None else temps:
        for q in contour(T, float(c), lmin, f):
            r = q[:, ::-1]; x, y = fv.nx(r), fv.ny(r); d = np.gradient(q, axis=0); n = np.c_[-d[:, 1], d[:, 0]] / np.hypot(*d.T)[:, None]; n = n * np.sign(np.nansum(n[:, 0] * x + n[:, 1] * y)); g = np.nan_to_num(f.G(r))
            for ty, I in W.items():
                for a, b in spans(bridge(q, border(q, n, I) & seaward(n, ty))):
                    u, m = q[a:b], n[a:b]
                    if length(u) < lmin or behind(f, u, m): continue
                    up = lambda e: float(np.nanmean(e.wx(r[a:b]) * x[a:b] + e.wy(r[a:b]) * y[a:b])) * SIDE
                    o.append(dict(k=0, c=float(c), ty=ty, xy=u, wn=m, len=length(u), G=float(g[a:b].mean()), ff=float(np.nanmean(p_['h'](r[a:b]))), nx=float(np.nanmean(x[a:b])), ny=float(np.nanmean(y[a:b])), dv=up(fv), de=up(fu), lat=float(u[:, 1].mean() / K.KY + 36), lon=float(u[:, 0].mean() / K.KX + 140), ext=u, extn=m, core=(0, len(u))))
    return o


def f_candidates(p_, thr=0.0, lmin=L_MIN, types='南東'):
    """以前の方法(f_lines): STEP_T ℃おきの等温線のうち、前線形成関数の条件を満たす線すべて。p_ = prepare の結果"""
    T = p_['T']; return [m for c in np.arange(np.ceil(np.nanmin(T) / STEP_T) * STEP_T, np.nanmax(T), STEP_T) for m in trace(p_, T - c, thr, lmin, types, True, float(c))]


def normal(q, b, wn):
    """線 q の点ごとの、線に直角な単位ベクトル(暖かい側を向くように、もとの等温線 b の wn に合わせる)"""
    d = np.gradient(q, axis=0); n = np.c_[-d[:, 1], d[:, 0]] / np.maximum(np.hypot(*d.T), 1e-9)[:, None]; return n * np.where((n * wn[cKDTree(b).query(q)[1]]).sum(1).mean() >= 0, 1, -1)


def along(z, sg):
    """線に沿ったならし(幅 sg 点のガウス)。両端は点対称に折り返す(端の位置が動かないように)"""
    n = min(len(z) - 1, int(4 * sg)); return gaussian_filter1d(np.r_[2 * z[0] - z[1:n + 1][::-1], z, 2 * z[-1] - z[-n - 1:-1][::-1]], sg)[n:n + len(z)]


def shift(q, wn, H, R=RANGE):
    """等温線の点 q(STEP おき)、暖かい側への単位ベクトル wn、前線形成関数の格子 H から、±R km の中の H の重心へ寄せた線"""
    s = np.arange(-R, R + .1, 1.0); n = normal(q, q, wn); f = np.nan_to_num(np.clip(RI(AX, H, bounds_error=False)((q[:, None] + s[None, :, None] * n[:, None]).reshape(-1, 2)[:, ::-1]), 0, None)).reshape(len(q), -1)
    p = q + ((f * s).sum(1) / np.maximum(f.sum(1), 1e-9))[:, None] * n; return resample(np.c_[along(p[:, 0], SIG / STEP), along(p[:, 1], SIG / STEP)])


def adjust(m, p_):
    """選んだ等温線 m(trace の結果)の位置を直した線。長さ・位置・傾度なども、直した線の上の値にする。もとの等温線は base に残す"""
    q = shift(m['xy'], m['wn'], p_['H']); n = normal(q, m['xy'], m['wn']); r = q[:, ::-1]
    return dict(m, xy=q, wn=n, ext=q, extn=n, core=(0, len(q)), len=length(q), G=float(np.nanmean(p_['f'].G(r))), ff=float(np.nanmean(p_['h'](r))), lat=float(q[:, 1].mean() / K.KY + 36), lon=float(q[:, 0].mean() / K.KX + 140), base=dict(xy=m['xy'], wn=m['wn']))


def away(p, q):
    """線 q(後の時刻)の、線 p(前の時刻)からの離れ(km)= q の点から p の一番近い点までの距離の中央値"""
    return float(np.median(cKDTree(p).query(q)[0]))


def chain(Q):
    """続く時刻の候補 Q = [[(合計, 線の点), …], …](1時間おき)から、離れ JUMP km 以内(1時間の途切れは可)でつながり、合計の和が一番大きいつながりを選ぶ。[(時刻の番号, 候補の番号), …]"""
    B = []
    for k, q in enumerate(Q):
        r = []
        for w, p in q:
            b = (w, None)
            for g in (1, 2):
                for m in range(len(Q[k - g]) if k >= g else 0):
                    s = B[k - g][m][0] + w
                    if s > b[0] and away(Q[k - g][m][1], p) <= JUMP: b = (s, (k - g, m))
            r.append(b)
        B.append(r)
    e = [(b[0], (k, m)) for k, r in enumerate(B) for m, b in enumerate(r)]; p = max(e)[1] if e else None; o = []
    while p: o.append(p); p = B[p[0]][p[1]][1]
    return o[::-1]


def picks(D):
    """選んだ線の {時刻: (等温線の温度, 緯度, 経度)}(kanto_profile_runs.py の出力)"""
    import pandas as pd
    R = pd.read_csv(f'{D}/profile_runs.csv.gz', parse_dates=['t']).drop_duplicates('t'); return {t: (c, a, b) for t, c, a, b in zip(R.t, R.c, R.lat, R.lon)}


def total(m):
    """温度傾度の合計(線に沿った平均 × 長さ、℃)。等温線を選ぶときの値"""
    return m['G'] * m['len'] / 100


def lines(F, V, U, thr=0, lmin=L_SEG, types='南東', check=True, pick=None, move=True):
    """F = 気温、V = 南風成分、U = 西風成分(東風成分 = −U)の格子から、前線ライン(1時刻に1本。なければ空のリスト)。候補のうち温度傾度の合計(total)が一番大きいもの。pick = (温度, 緯度, 経度)なら、その線を引き直す。thr・check・move は以前の方法の名残で、使わない
      c 等温線の温度 / ty 型(風の境目が南風か東風か) / xy 線の点 / len 長さ km / G 温度傾度の平均 ℃/100 km / ff 前線形成関数の平均(参考) / nx, ny 暖かい側を向く単位ベクトルの平均 / wn 点ごとの、線に直角で暖かい側を向く単位ベクトル / dv, de 寒気側から暖気側へ SIDE km 進む間の、南風成分・東風成分の増え方(ならした場の、線の上の傾きから)[m/s] / ext・extn は xy・wn と同じ"""
    if np.isnan(F).all() or np.isnan(V).all(): return []
    C = candidates(prepare(F, V, U), lmin, types, None if pick is None else [pick[0]]); m = max(C, key=total, default=None) if pick is None else min(C, key=lambda m: abs(m['lat'] - pick[1]) + abs(m['lon'] - pick[2]), default=None); return [m] if m else []


def f_lines(F, V, U, thr, lmin=L_MIN, types='南東', check=True, pick=None, move=True):
    """以前の方法(2026-12-28〜30)。F = 気温、V = 南風成分、U = 西風成分(東風成分 = −U)の格子から、前線ライン(1時刻に1本。なければ空)。STEP_T ℃おきの等温線のうち、線に沿った前線形成関数の合計(平均 × 長さ)が一番大きいもの。thr は数か、数のリスト(リストなら r['k'] に番号)
      ty 型(types のうち当てはまるもの。両方なら '南東'。check=False なら、当てはまる型ごとに1つずつ返す)。pick = (温度, 緯度, 経度)なら、合計が一番大きい線ではなく、その線を、位置を直して(adjust)返す(move=False なら等温線のまま) / c 等温線の温度 / xy 線の点 / len 長さ km / G 温度傾度の平均 / ff 前線形成関数の平均 / nx, ny 暖かい側を向く単位ベクトルの平均 / wn 線の点ごとの、線に直角で暖かい側を向く単位ベクトル
      dv, de = 寒気側から暖気側へ SIDE km 進む間の、南風成分・東風成分の増え方(ならした場の、線の上の傾きから)[m/s] / ext 延ばした線(今は xy を含む、同じ条件の部分)、extn その単位ベクトル"""
    if np.isnan(F).all() or np.isnan(V).all(): return []
    p_ = prepare(F, V, U); o, was = [], {}
    for k, th in enumerate(np.atleast_1d(thr)):
        if float(th) not in was:
            was[float(th)] = max(f_candidates(p_, th, lmin, types), key=lambda m: m['ff'] * m['len'], default=None) if pick is None else min(trace(p_, p_['T'] - pick[0], th, lmin, types, True, float(pick[0])), key=lambda m: abs(m['lat'] - pick[1]) + abs(m['lon'] - pick[2]), default=None)
            if pick is not None and move and was[float(th)]: was[float(th)] = adjust(was[float(th)], p_)
        m = was[float(th)]
        if m: o += [dict(m, k=k)] if check else [dict(m, k=k, ty=t) for t in m['ty']]
    return o


def band_lines(F, V, U, thr, lmin=L_MIN, types='南東', check=True):
    """2026-12-28 までの前線ライン(比べる試し用): 帯の真ん中の気温 T*(場所ごとに変わる)の線。1時刻に何本でも(長い順)"""
    if np.isnan(F).all() or np.isnan(V).all(): return []
    p_ = prepare(F, V, U); return sorted((dict(m, k=k) for k, th in enumerate(np.atleast_1d(thr)) for m in trace(p_, band_center(p_['T'], p_['H']), th, lmin, types, check)), key=lambda m: -m['len'])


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
