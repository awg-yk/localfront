"""条件②に「風の不連続」を入れる試し(2027-01-01、ユーザー「幅の狭い風の不連続線は①でも②でも入れていなかった。ドロネーの三角形から条件として追加したい」)。
気温は kanto_weak_edge_test.py の案(2 ℃以上の辺を三角形づたいに同じ側でたどり、5 ℃以上の組で長さを測る)のまま、風の条件だけを変える。D = 暖かい側の風 - 冷たい側の風(ベクトル)
  なし = 風を問わない / 片側 = 暖かい側だけに海からの風(今) / 差x = |D| が x m/s 以上 / 片差x = 片側 かつ 差x
  境x = D のうち、ぶつかる向き(暖かい側→冷たい側)か低気圧性にすれ違う向きの成分が x m/s 以上(どちらか大きい方)
  渦 = 三角形の3地点の風から出した渦度が正(低気圧性)の三角形だけを通れる / 渦収 = 渦度が正で収束 / 片渦 = 片側 かつ 渦 / 差渦x = 差x かつ 渦
  片均 = 片側 で、つながりの中の5 ℃以上の組の「低気圧性にすれ違う成分」の平均が正 / 均 = 風を問わずにつなぎ、平均だけを見る
使い方: kanto_wind_link_test.py と同じ引数 [風の条件をコンマ区切り]"""
import sys, os
import numpy as np
from scipy.spatial import Delaunay
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import kanto_wind_link_test as G
LINK = float(os.environ.get('LINK', 2)); G.RULES = sys.argv.pop().split(',') if len(sys.argv) > 7 else ['なし', '片側', '差1', '差2', '差3', '差4', '境1', '境2', '境3', '渦', '渦収', '片渦', '片差2', '差渦2']


class Net(G.Net):
    def __init__(s, T, ws, wd, xy):
        super().__init__(T, ws, wd, xy); A, B = s.A, s.B; r = np.arange(len(T))[:, None]; ds = np.hypot(*(xy[A] - xy[B]).T); s.q = np.nan_to_num(s.dT / np.minimum(ds, 10) * 10 * (ds < 10) + s.dT * (ds >= 10), nan=-1).round(3); w = T[:, A] >= T[:, B]; s.h, s.c = np.where(w, A, B), np.where(w, B, A)
        U, V = s.U, s.V; du, dv = U[r, s.h] - U[r, s.c], V[r, s.h] - V[r, s.c]; nx, ny = (xy[s.c] - xy[s.h]).transpose(2, 0, 1) / ds; s.D, s.conv, s.cyc = np.hypot(du, dv), du * nx + dv * ny, du * ny - dv * nx
        pid = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(A, B))}; s.tri = Delaunay(xy).simplices; E = np.array([[pid.get((min(a, b), max(a, b)), -1) for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2]))] for t in s.tri.tolist()]); s.E = E
        L = [(E[t, a], E[t, b], t) for t in range(len(E)) for a, b in ((0, 1), (1, 2), (0, 2)) if E[t, a] >= 0 and E[t, b] >= 0]; s.e1, s.e2, s.et = np.array(L).T
        p, q, o = (xy[s.tri[:, k]] for k in (0, 1, 2)); x1, y1, x2, y2 = *(q - p).T, *(o - p).T; det = (x1 * y2 - x2 * y1)
        def grad(Z): a, b = Z[:, s.tri[:, 1]] - Z[:, s.tri[:, 0]], Z[:, s.tri[:, 2]] - Z[:, s.tri[:, 0]]; return (a * y2 - b * y1) / det, (b * x1 - a * x2) / det
        (ux, uy), (vx, vy) = grad(U), grad(V); s.zeta, s.con = (vx - uy) * 100, -(ux + vy) * 100      # m/s/100 km = 1e-5 /s

    def masks(s, i, m):
        """辺の条件, 三角形の条件"""
        one = s.bd[i] | s.ok[i]; x = float(m.lstrip('なし片側差境渦収均') or 0); al = np.ones(len(s.A), bool); tr = np.ones(len(s.tri), bool)
        with np.errstate(invalid='ignore'):
            if '渦' in m: tr = s.zeta[i] > 0
            if '収' in m: tr = tr & (s.con[i] > 0)
            if '片' in m: al = al & one
            if '差' in m and x: al = al & (s.D[i] >= x)
            if '境' in m: al = al & (np.maximum(s.conv[i], s.cyc[i]) >= x)
        return al, tr

    def rule(s, i, m):
        al, tr = s.masks(i, m); k = s.v[i] & al; b = al & (s.q[i] >= LINK) | k
        if '渦' in m: e = np.zeros(len(s.A), bool); e[s.E[tr][s.E[tr] >= 0]] = True; k = k & e
        k = np.flatnonzero(k)
        if not len(k): return np.nan, k
        h, c = s.h[i], s.c[i]; g = tr[s.et] & b[s.e1] & b[s.e2] & ((h[s.e1] == h[s.e2]) | (c[s.e1] == c[s.e2])); n = len(s.A); l = connected_components(coo_matrix((np.ones(g.sum()), (s.e1[g], s.e2[g])), shape=(n, n)), directed=False)[1]; o = (-1, k)
        for u in np.unique(l[k]):
            q = k[l[k] == u]
            if '均' in m and not (np.nanmean(s.cyc[i][q]) > 0 and np.nanmean(s.conv[i][q]) > 0): continue
            d = s.DM[np.ix_(q, q)].max(); o = (d, q) if d > o[0] else o
        return o


G.Net = Net
if __name__ == '__main__': G.main()
