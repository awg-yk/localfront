"""前線ラインと、海からの風 1.5 m/s の等値線の距離と、離れる理由(2026-12-23 ユーザーの質問。条件には使っていない)。
採用中の事例の期間の、条件を満たす線を5 km ごとの点に分け、点ごとに
  d = 1.5 m/s の等値線までの一番短い距離(km)、z0 = 線の上の風の成分、zw = 暖気側15 km の風の成分(条件はこれの線全体の平均 >= 1.5)
使い方: PYTHONPATH=. python3 kanto_line_contour_distance.py <hourly.pkl> <stations.csv> <data/trial> <出力 csv.gz>"""
import sys, pickle
import numpy as np, pandas as pd, contourpy
from multiprocessing import Pool
from scipy.interpolate import RegularGridInterpolator as RI
from scipy.spatial import cKDTree
import kanto_grid as K
from kanto_common import load_stations
from kanto_profile_events import is_boso


def one(t):
    v = lambda k: np.array([A[n][k].get(t, np.nan) for n in names]); ws, wd = v('ws'), np.radians(v('wd')); V, U = -ws * np.cos(wd), -ws * np.sin(wd); V[ws == 0] = U[ws == 0] = 0
    G, TFP, nx, ny = K.gradients(K.interp(xy, v('temp'), mask)); V, U = K.interp(xy, V, mask), K.interp(xy, U, mask); o = []; f = lambda a, q: RI((K.GY[:, 0], K.GX[0]), a, bounds_error=False)(q[:, ::-1])
    for i, r in enumerate(K.front_runs(G, TFP, nx, ny, V, 13.0, 50, U=U)):
        S, E = bool(K.south_line(r)), bool(K.east_line(r))
        if is_boso(r['xy']) or not (S or E): continue
        ty = '東' if E and (not S or -r['wu'] > r['wv']) else '南'; Z = V if ty == '南' else -U; p = r['xy']
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; q = np.arange(0, s[-1], 5.); q = np.c_[np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])]
        n = np.c_[f(np.nan_to_num(nx), q), f(np.nan_to_num(ny), q)]; c = [x for x in contourpy.contour_generator(K.GX[0], K.GY[:, 0], np.ma.masked_invalid(Z)).lines(1.5)]
        c = np.concatenate([np.c_[np.interp(np.linspace(0, len(x) - 1, len(x) * 4), range(len(x)), x[:, 0]), np.interp(np.linspace(0, len(x) - 1, len(x) * 4), range(len(x)), x[:, 1])] for x in c]) if c else np.empty((0, 2))
        d = cKDTree(c).query(q)[0] if len(c) else np.full(len(q), np.nan)
        for a, b, e, z0, zw in zip(q[:, 0], q[:, 1], d, f(Z, q), f(Z, q + 15 * n)): o.append((t, i, ty, round(a / K.KX + 140, 3), round(b / K.KY + 36, 3), e, z0, zw))
    return o


A = pickle.load(open(sys.argv[1], 'rb')); S_ = load_stations(sys.argv[2]); names = [n for n in S_ if n in A]; xy = K.station_xy(S_, names); mask = K.make_mask(xy)
if __name__ == '__main__':
    X = pd.read_csv(f'{sys.argv[3]}/event_exclusions.csv', parse_dates=['start', 'end']); X = X[X.excluded.isna()]; H = sorted({t for a, b in zip(X.start, X.end) for t in pd.date_range(a, b, freq='h')})
    with Pool(4) as p: R = pd.DataFrame([r for o in p.map(one, H, chunksize=20) for r in o], columns=['t', 'i', 'ty', 'lon', 'lat', 'd', 'z0', 'zw'])
    R.to_csv(sys.argv[4], index=False); print('時刻', len(H), '線', R.groupby(['t', 'i']).ngroups, '点', len(R))
    for ty, q in [('全', R), *R.groupby('ty')]:
        far = q[~(q.d <= 15)]; g = q.groupby(['t', 'i']); L = pd.DataFrame(dict(d=g.d.mean(), sh=g.zw.apply(lambda s: (s.dropna() >= 1.5).mean()), far=g.d.apply(lambda s: (~(s <= 15)).mean())))
        print(ty, '点の距離 中央値', q.d.median().round(1), '5km以内', (q.d <= 5).mean().round(2), '10km以内', (q.d <= 10).mean().round(2), '15km超', round(len(far) / len(q), 2), '30km超', (q.d > 30).mean().round(2))
        print('   15km超の点: 暖気側15kmでも1.5未満', ((far.z0 < 1.5) & (far.zw < 1.5)).mean().round(2), ' 線の上ですでに1.5以上(等値線は寒気側)', (far.z0 >= 1.5).mean().round(2), ' その他', (~(far.z0 >= 1.5) & ~(far.zw < 1.5)).mean().round(2))
        print('   線ごと: 暖気側の風1.5以上の長さの割合', L.sh.quantile([.05, .1, .25, .5]).round(2).to_dict(), ' 半分未満の線', (L.sh < .5).mean().round(3), ' 7割未満', (L.sh < .7).mean().round(3), ' 半分より多くが15km超', (L.far > .5).mean().round(3))
    far = R[~(R.d <= 15)].copy(); far['why'] = np.where(far.z0 >= 1.5, '強い側', np.where(far.zw < 1.5, '弱い側', '他')); B = lambda x: np.select([(x.lon < 139.5), (x.lon < 140) & (x.lat < 35.8), (x.lon >= 140.3) & (x.lat < 36)], ['西部', '東京湾周辺', '九十九里・銚子'], '内陸・茨城')
    print(pd.crosstab(B(far), far.why).to_string()); print('点の全体', pd.Series(B(R)).value_counts().to_dict())
