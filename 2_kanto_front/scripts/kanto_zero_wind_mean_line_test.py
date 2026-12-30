"""試し(2026-12-30、ユーザー「東西成分や南北成分の 0 m/s の線の波と、等温線の波を足すのが良さそう。等温線の決め方はまだ」)。採用していない。
等温線は仮に、今の選び方(F の合計が一番大きい1本。±10 km に寄せる前)。線を横切る断面ごとに、風の成分(南の型 = 南風、東の型 = 東風。10 km でならした風)が寒気側で負・暖気側で正に変わる所(0 m/s の線)を ±20 km(アメダスの間隔)の中で探し、
  中間の風 = 0 m/s の代わりに、断面の両端(±20 km)の風の平均の値になる所(「風の境の真ん中」)。中間の風と真ん中 = 等温線とそれの中間
  真ん中 = 等温線と 0 の線の中間(「波を足して2で割る」) / 0の線 = 0 の線そのもの。0 の線がない所は、どちらも等温線のまま。最後に線に沿って10 kmでならす
使い方: python3 kanto_zero_wind_mean_line_test.py <hourly.pkl> <地点.csv> <data> <何時刻おき> <監視局のキャッシュ.pkl> <出力.pkl>"""
import sys, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.interpolate import RegularGridInterpolator as RI
import kanto_front_line as FL, kanto_region_line_test as RT, kanto_region_mean_test as RM, kanto_edge_cut_line_test as EC
R = 20
S = np.arange(-R, R + .1, 1.)


def zero(q, wn, p, ty, mid=False):
    """点ごとの、等温線から 0 m/s の線までの距離(km、暖気側が正。なければ NaN)"""
    n = FL.normal(q, q, wn); W = p['fv'].W if ty == '南' else p['fu'].W; w = RI(FL.AX, W, bounds_error=False)((q[:, None] + S[None, :, None] * n[:, None]).reshape(-1, 2)[:, ::-1]).reshape(len(q), -1); o = np.full(len(q), np.nan)
    for k, z in enumerate(w):
        f = np.flatnonzero(np.isfinite(z))
        if mid and len(f): z = z - (z[f[0]] + z[f[-1]]) / 2 if z[f[-1]] > z[f[0]] and len(f) >= 21 else z * np.nan
        j = np.flatnonzero((z[:-1] < 0) & (z[1:] >= 0))
        if len(j): c = S[j] - z[j] / (z[j + 1] - z[j]); o[k] = c[np.argmin(abs(c))]
    return o, n


def move(q, n, d): z = q + np.nan_to_num(d)[:, None] * n; return FL.resample(np.c_[FL.along(z[:, 0], FL.SIG / FL.STEP), FL.along(z[:, 1], FL.SIG / FL.STEP)])


def one(i):
    if RT.H[i] not in RT.PK: return None
    F, p, W = RM.fields(i); L = FL.lines(*F, 0, pick=RT.PK[RT.H[i]])
    if not L: return None
    m = L[0]; b = m['base']; ty = '南' if abs(b['wn'][:, 1]).mean() >= abs(b['wn'][:, 0]).mean() else '東'; d, n = zero(b['xy'], b['wn'], p, ty); e = zero(b['xy'], b['wn'], p, ty, True)[0]; Q = {'等温線': b['xy'], '今の線': m['xy'], '真ん中': move(b['xy'], n, d / 2), '0の線': move(b['xy'], n, d), '中間の風と真ん中': move(b['xy'], n, e / 2), '中間の風': move(b['xy'], n, e)}
    s = {}
    for k, q in Q.items(): v = EC.crossed(i, q, m)[0]; s[k] = dict(RT.score(q, i, m, p), 差のない組=100. * bool(len(v) and (v < 1).any()))
    return dict(i=i, t=RT.H[i], ty=ty, d=d, e=e, Q=Q, s=s)


if __name__ == '__main__':
    HP, SPT, D, ST, AP, OUT = sys.argv[1:7]; RT.setup(HP, SPT, D); _, RT.LW.AX, RT.AQ = pickle.load(open(AP, 'rb')); I = sorted({j for i in range(0, len(RT.H) - 1, int(ST)) for j in (i, i + 1)})
    with Pool(4) as pool: Z = [z for z in pool.imap(one, I, chunksize=8) if z]
    pickle.dump(Z, open(OUT, 'wb')); d = np.concatenate([z['d'] for z in Z]); h = np.array([np.isfinite(z['d']).mean() for z in Z]); print('時刻', len(Z), '型', pd.Series([z['ty'] for z in Z]).value_counts().to_dict()); print('0の線が±20 kmにある: 点', np.isfinite(d).mean().round(2), ' 線の全部にない時刻', (h == 0).mean().round(2), ' 半分以上ある時刻', (h >= .5).mean().round(2), ' 9割以上', (h >= .9).mean().round(2), '型ごと', {k: round(float(np.mean([a for a, z in zip(h, Z) if z['ty'] == k])), 2) for k in '南東'}); print('等温線から0の線まで(暖気側が正) 5,25,50,75,95%', np.nanpercentile(d, [5, 25, 50, 75, 95]).round(1), ' 絶対値の中央', np.nanmedian(abs(d)).round(1))
    e = np.concatenate([z['e'] for z in Z]); print('中間の風がある点', np.isfinite(e).mean().round(2), '距離', np.nanpercentile(e, [5, 25, 50, 75, 95]).round(1)); T = {(z['t']): z for z in Z}
    for nm, Y in (('全部', Z), ('0の線が半分以上ある時刻', [z for z, a in zip(Z, h) if a >= .5])):
        O = pd.DataFrame({k: pd.DataFrame([z['s'][k] for z in Y]).mean() for k in Z[0]['s']}).T; mv = {k: [FL.away(z['Q'][k], T[z['t'] + pd.Timedelta('1h')]['Q'][k]) for z in Y if z['t'] + pd.Timedelta('1h') in T] for k in O.index}; O['1時間の動き'] = {k: np.median(v) for k, v in mv.items()}; O['20km超の動き%'] = {k: 100 * np.mean(np.array(v) > 20) for k, v in mv.items()}; print(nm, len(Y)); print(O.round(2).drop(columns=['頂上弱', '長さ', '交差', 'F1']).to_string())
