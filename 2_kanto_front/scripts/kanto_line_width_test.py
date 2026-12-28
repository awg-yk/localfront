"""等温線からのずれを何℃まで許すかの比べ(2026-12-28)。採点には、線を引くのに使っていない大気汚染の監視局(AEROS、道路沿いを除く、標高200 m以下)の気温と風を使う: 線の両側15 km の局の平均の差。気温差(℃)、線に直角な風の差(m/s。大きいほど両側から風が集まる)、等温線との角度(中央値)、30°より大きくずれる所の割合、曲がり(°/100 km)、長さ(km)。差の範囲は、日ごとに取り直した95%(幅0 = 等温線1本 との差)。
使い方: python3 kanto_line_width_test.py <hourly.pkl> <地点.csv> <data> <何時刻おきか> <aeros_load の出力.pkl> [ほかの年度.pkl ...]"""
import sys
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_front_line as FL, kanto_path_line_test as PL, kanto_line_method_compare as MC
KS = (0, .3, .5, .7, 1, 1.5); R_SIDE = 15; val = PL.val


def aeros(p):
    Q = pd.read_pickle(p); s = Q['st']; s = s[(s.alt.fillna(0) <= 200) & ~s.road.astype(bool) & s.lon.between(139, 141) & s.lat.between(34.9, 37)]; r = np.radians(Q['WD'].where(Q['WD'] <= 16) * 22.5); c = Q['WD'] == 17
    X = {k: ((x + x.shift(-1)) / 2)[[a for a in x.columns if a in s.index]] for k, x in dict(T=Q['TEMP'], U=(-Q['WS'] * np.sin(r)).where(~c, 0), V=(-Q['WS'] * np.cos(r)).where(~c, 0)).items()}; h = H[(H >= X['T'].index[0]) & (H <= X['T'].index[-2])]; return s[['lat', 'lon']], {k: x.reindex(h) for k, x in X.items()}


def sides(q, n, T, V, U):
    d, j = cKDTree(q).query(AX); s = ((AX - q[j]) * n[j]).sum(1); k = (j > 0) & (j < len(q) - 1) & (abs(s) <= R_SIDE); o = []
    for z, g in ((T, 1), (U * n[j, 0] + V * n[j, 1], -1)):
        w, c = k & (s > 0) & np.isfinite(z), k & (s < 0) & np.isfinite(z); o.append(g * (z[w].mean() - z[c].mean()) if w.sum() >= 3 and c.sum() >= 3 else np.nan)
    return o


def one(i):
    if H[i] not in PK: return None
    F, V, U = (K.interp(C['xy'], C[k][i], C['mask']) for k in 'TVU'); L = FL.lines(F, V, U, 0, pick=PK[H[i]], move=False)
    if not L: return None
    m, p, o = L[0], FL.prepare(F, V, U), []; gx, gy = K.gradients(p['T'])[2:]
    for k in KS:
        q = PL.path(m['xy'], m['c'], p['T'], p['H'], k) if k else m['xy']; n = PL.normal(q, m['xy'], m['wn']); a = np.degrees(np.arccos(np.clip(abs(n[:, 0] * val(gx, q) + n[:, 1] * val(gy, q)), 0, 1))); r = np.unwrap(np.arctan2(*np.gradient(q, axis=0).T[::-1])); o.append([*sides(q, n, AQ['T'][i], AQ['V'][i], AQ['U'][i]), np.nanmedian(a), np.nanmean(a > 30) * 100, np.degrees(abs(np.diff(r)).sum()) / FL.length(q) * 100, FL.length(q)])
    return H[i], o


if __name__ == '__main__':
    C = MC.load(*sys.argv[1:4]); H = C['H']; PK = FL.picks(sys.argv[3])
    with Pool(3) as p: A = p.map(aeros, sys.argv[5:])
    st = pd.concat([a[0] for a in A]); st = st[~st.index.duplicated(keep='last')]; AX = np.c_[(st.lon - 140) * K.KX, (st.lat - 36) * K.KY]; AQ = {k: pd.concat([a[1][k] for a in A]).reindex(index=H, columns=st.index).values.astype(float) for k in 'TUV'}
    with Pool(4) as p: R = [r for r in p.imap(one, range(0, len(H), int(sys.argv[4])), chunksize=10) if r]
    Z = np.array([r[1] for r in R]); d = np.array([str(r[0].date()) for r in R]); g = np.random.default_rng(1); D = pd.DataFrame(index=[f'±{k}' if k else '等温線1本' for k in KS])
    for a, n in enumerate(('気温差', '風の差')):
        z = Z[:, :, a]; ok = np.isfinite(z).all(1); z, e = z[ok], d[ok]; ix = [np.flatnonzero(e == u) for u in np.unique(e)]; B = np.array([(z[j] - z[j][:, [0]]).mean(0) for j in (np.concatenate([ix[q] for q in g.integers(0, len(ix), len(ix))]) for _ in range(500))]); D[f'{n}({ok.sum()}時刻)'] = z.mean(0).round(2); D[n + 'の増え方95%'] = ['%+.2f〜%+.2f' % tuple(q) for q in np.quantile(B, [.025, .975], axis=0).T]
    for a, n, f in ((2, '角度', np.median), (3, '30°超%', np.mean), (4, '曲がり', np.median), (5, '長さ', np.median)): D[n] = f(Z[:, :, a], axis=0).round(1)
    print(len(R), '時刻', len(st), '局'); print(D.to_string())
