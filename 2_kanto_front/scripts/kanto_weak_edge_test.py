"""条件②のつなぎ方の試し その3(2027-01-01、ユーザーの考え「1 ℃未満や2 ℃未満の、ほぼ気温差のない区間に前線を引くことはない」)。
隣どうしの組(三角形の辺)のうち、気温差が x ℃未満の辺は前線が横切れない切れ目とし、x ℃以上の辺だけをたどって 5 ℃以上の組(暖かい側だけに海からの風)をつなぐ。長さは5 ℃以上の組だけで測る。10 km 未満の辺は ℃/10 km に直す(5 ℃の条件と同じ)
  温x = 同じ地点を使う辺をたどる(風は問わない)
  角x = 同じ三角形の2辺をたどり、2辺が共有する地点が両方で同じ側(どちらでも暖かい側、またはどちらでも冷たい側)であること。線が三角形に1つの辺から入り別の辺から出る形になる(風は問わない)
  角風x = 角x で、さらに辺の暖かい側の地点だけに海からの風があること
  角暖x = 角x で、辺の暖かい側の地点に海からの風があること(冷たい側の風は問わない)。数える5 ℃以上の組も同じ風の条件にする
  塊x = x ℃未満の辺だけで地点をつなぎ「空気のかたまり」に分け、別のかたまり(どちらも2地点以上)にまたがる5 ℃以上の組を、かたまりの組ごとにまとめて長さを測る
使い方: kanto_wind_link_test.py と同じ引数 [試すつなぎ方をコンマ区切り]"""
import sys
import numpy as np
from scipy.spatial import Delaunay
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import kanto_wind_link_test as G
G.RULES = sys.argv.pop().split(',') if len(sys.argv) > 7 else ['共', '境0', '温1', '温2', '温3', '角1', '角2', '角3', '角4', '角風0', '角風1', '角風2', '角風3']


class Net(G.Net):
    def __init__(s, T, ws, wd, xy):
        super().__init__(T, ws, wd, xy); A, B = s.A, s.B; n = len(A); ds = np.hypot(*(xy[A] - xy[B]).T); s.q = s.dT / np.minimum(ds, 10) * 10 * (ds < 10) + s.dT * (ds >= 10); s.w = T[:, A] >= T[:, B]; s.n = len(xy)
        h = np.where(s.w, A, B); i = np.arange(len(T))[:, None]
        with np.errstate(invalid='ignore'): s.ws = (s.V[i, h] >= 1) | (-s.U[i, h] >= 1)
        s.ok0, s.any = s.ok, s.v & s.ws; s.ok = s.any
        pid = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(A, B))}; s.JT = np.eye(n, dtype=bool)
        for t in Delaunay(xy).simplices:
            e = [x for x in (pid.get(tuple(sorted((int(t[a]), int(t[b]))))) for a, b in ((0, 1), (1, 2), (0, 2))) if x is not None]
            s.JT[np.ix_(e, e)] = True

    def rule(s, i, m):
        if m[0] not in '温角塊': s.ok = s.ok0; z = super().rule(i, m); s.ok = s.any; return z
        ok = s.any[i] if '暖' in m or m[0] == '塊' else s.ok0[i]; k = np.flatnonzero(ok)
        if not len(k): return np.nan, k
        x = float(m.lstrip('温角風暖塊')); z = np.nan_to_num(s.q[i], nan=-1).round(3)
        if m[0] == '塊':
            e = np.flatnonzero((z >= 0) & (z < x)); l = connected_components(coo_matrix((np.ones(len(e)), (s.A[e], s.B[e])), shape=(s.n, s.n)), directed=False)[1]; c = np.bincount(l); a, b = l[s.A[k]], l[s.B[k]]; k = k[(a != b) & (c[a] >= 2) & (c[b] >= 2)]
            if not len(k): return 0., np.flatnonzero(ok)
            g = np.sort(np.c_[l[s.A[k]], l[s.B[k]]], 1); o = (-1, k)
            for u in np.unique(g, axis=0): q = k[(g == u).all(1)]; d = s.DM[np.ix_(q, q)].max(); o = (d, q) if d > o[0] else o
            return o
        b = np.flatnonzero(ok | ((z >= x) & (s.bd[i] if '風' in m else s.ws[i] if '暖' in m else True))); J = s.JS[np.ix_(b, b)]
        if m[0] == '角': w = s.w[i][b]; h, c = np.where(w, s.A[b], s.B[b]), np.where(w, s.B[b], s.A[b]); J = s.JT[np.ix_(b, b)] & ((h[:, None] == h) | (c[:, None] == c))
        l = connected_components(coo_matrix(J), directed=False)[1]; o = (-1, k); five = np.isin(b, k)
        for u in np.unique(l[five]):
            q = b[(l == u) & five]; d = s.DM[np.ix_(q, q)].max(); o = (d, q) if d > o[0] else o
        return o


G.Net = Net
if __name__ == '__main__': G.main()
