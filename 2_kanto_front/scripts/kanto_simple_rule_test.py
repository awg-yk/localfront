"""観測値だけの、できるだけ単純な条件の比較(2027-01-01、ユーザー「補間せずに、観測値だけで簡単に事例を拾える条件にしたい」)。
数える組 = 隣どうしの2地点で 5 ℃以上の差があり、風の条件を満たすもの(つなぐための2 ℃・三角形づたいの決まりは使わない)
  風の条件: 片側 = 暖かい側だけに海からの風 / 境1 = 風がぶつかるか低気圧性にすれ違う成分が1 m/s 以上 / 片境1 = 両方
  広がりの条件: 全 = 一番遠い2組の真ん中どうしが50 km 以上 / 共 = 同じ地点を使ってつながった中で50 km 以上 / 数n = 組が n 組以上
名前は「風の条件:広がり」
使い方: kanto_wind_link_test.py と同じ引数 条件(コンマ区切り)"""
import sys
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
RULES = sys.argv.pop()
import kanto_wind_break_test as X
G = X.G; G.RULES = RULES.split(',')


class Net(X.Net):
    def rule(s, i, m):
        if ':' not in m: return super().rule(i, m)
        a, b = m.split(':'); k = np.flatnonzero(s.v[i] & s.masks(i, a)[0])
        if not len(k): return np.nan, k
        if b[0] == '数': return (99. if len(k) >= int(b[1:]) else 0.), k
        if b == '全': return s.DM[np.ix_(k, k)].max(), k
        l = connected_components(coo_matrix(s.JS[np.ix_(k, k)]), directed=False)[1]; return max(((s.DM[np.ix_(q, q)].max(), q) for u in range(l.max() + 1) for q in [k[l == u]]), key=lambda z: z[0])


G.Net = Net
if __name__ == '__main__': G.main()
