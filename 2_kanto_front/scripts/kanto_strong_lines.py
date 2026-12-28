"""隣どうしの2地点の組と、前線ラインのうち「5 ℃以上の組と少なくとも1つ交わる線」を選ぶ関数。
2026-12-28(ユーザー): ビューアに描く前線ライン(make_viewer_pair.py)と、位置・速さの計算(kanto_speed.hour_state)は、この線だけを使う。位置を直した線(kanto_front_line.adjust)では、直す前の等温線(base)で交わりを見る。5 ℃ は気温差の条件(kanto_profile_events.py)と同じ。"""
import numpy as np
from scipy.spatial import Delaunay
DMAX = 40     # これより長い組は使わない(km。山や海を大きくまたぐ外周の線)
T_MIN = 5.0   # ℃(10 km より近い組は ℃/10 km)


def neighbours(xy):
    """隣どうしの組か(np.triu_indices の順)。ドロネー三角形分割の辺で DMAX km 以内"""
    A, B = np.triu_indices(len(xy), 1); d = np.hypot(*(xy[A] - xy[B]).T); E = {tuple(sorted((int(t[a]), int(t[b])))) for t in Delaunay(xy).simplices for a, b in ((0, 1), (1, 2), (0, 2))}
    return (d <= DMAX) & np.array([(int(a), int(b)) in E for a, b in zip(A, B)])


def sides(xy, A, B, m):
    """組(A, B)を結ぶ線分が線 m と交わるか。0 = 交わらない(2回交わる = 同じ側にある、も含む)、+1 = A が暖気側、-1 = B が暖気側"""
    c = lambda o, u, v: (u[..., 0] - o[..., 0]) * (v[..., 1] - o[..., 1]) - (u[..., 1] - o[..., 1]) * (v[..., 0] - o[..., 0]); a, b, q, r = xy[A][:, None], xy[B][:, None], m['xy'][None, :-1], m['xy'][None, 1:]
    x = (c(q, r, a) * c(q, r, b) < 0) & (c(a, b, q) * c(a, b, r) < 0); return np.where(x.sum(1) % 2 == 1, np.sign(((xy[A] - xy[B]) * m['wn'][x.argmax(1)]).sum(1)), 0)


_P = {}


def strong(L, xy, T, tmin=T_MIN):
    """線 L(kanto_front_line.lines)のうち、気温差が tmin 以上の組と交わるもの。xy = 地点の位置(km)、T = その気温(欠測は nan)"""
    if not L: return L
    k = xy.tobytes()
    if k not in _P: A, B = np.triu_indices(len(xy), 1); q = neighbours(xy); _P[k] = (A[q], B[q], np.hypot(*(xy[A[q]] - xy[B[q]]).T))
    A, B, d = _P[k]; o = []
    for m in L:
        s = sides(xy, A, B, m.get('base', m)); v = (T[A] - T[B]) * s / np.minimum(d, 10) * 10; v = v[(s != 0) & np.isfinite(v)]
        if len(v) and v.max().round(3) >= tmin: o.append(m)
    return o
