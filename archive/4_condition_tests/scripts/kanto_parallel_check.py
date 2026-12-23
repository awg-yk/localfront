"""等温線と、海からの風の等値線は、前線の近くでどれだけ平行か(2026-12-23 ユーザーの質問)。
246事例の各時刻の前線ラインから、寒気側・暖気側へ d km 離れた点で、気温の傾きと風の成分の傾きの向きの違い(度。0 = 平行)を測る。比べるもの = 同じ場所で、気温だけ別の事例の時刻のもの(同じ型)。
使い方: PYTHONPATH=.:<このフォルダ> python3 kanto_parallel_check.py <hourly.pkl> <stations.csv> <data> <data/trial>"""
import sys
import numpy as np, pandas as pd
from multiprocessing import Pool
import kanto_grid as K, kanto_front_line_mid as FL, kanto_middle_line as MD
from kanto_profile_events import is_boso
from scipy.spatial import cKDTree
OFF = (-40, -30, -20, -10, 0, 10, 20, 30, 40)
def ang(f, h, r):
    x, y, a, b = f.nx(r), f.ny(r), h.wx(r), h.wy(r); return np.degrees(np.arccos(np.clip((x * a + y * b) / np.hypot(a, b) / np.hypot(x, y), -1, 1)))
def one(z):
    t, ty, t2 = z; F, V, U = MD.grids(t); F2 = MD.grids(t2)[0]; o = []
    for k in ty:
        W = V if k == '南' else -U; f = FL.Field(F, W); h = FL.Field(F2, W); st = cKDTree(MD.xy)
        for m in FL.lines(F, V, U, MD.THR, types=k):
            if is_boso(m['xy']): continue
            for d in OFF:
                p = m['xy'][::4] + d * m['wn'][::4]; r = p[:, ::-1]; o += [(t, k, d, *q) for q in zip(p[:, 0] / K.KX + 140, p[:, 1] / K.KY + 36, ang(f, f, r), ang(h, f, r), f.G(r), np.hypot(f.wx(r), f.wy(r)) * 100, st.query(p)[0])]
    return o
if __name__ == '__main__':
    MD.setup(*sys.argv[1:4]); X = pd.read_csv(f'{sys.argv[4]}/speed_spans.csv', parse_dates=['start', 'end']); H = [(t, e.ty) for e in X.itertuples() for t in pd.date_range(e.start, e.end, freq='h')][::2]; rg = np.random.default_rng(0); P = {k: [t for t, y in H if k in y] for k in '南東'}
    H = [(t, y, P[y[0]][rg.integers(len(P[y[0]]))]) for t, y in H]
    with Pool(4) as p: R = pd.DataFrame([r for o in p.imap(one, H, chunksize=20) for r in o], columns='t ty d lon lat a a2 G gw st'.split()).dropna()
    print('時刻', len(H)); g = R.groupby('d'); print(pd.DataFrame({'向きの違い中央値': g.a.median(), '30度以内%': g.a.apply(lambda s: (s < 30).mean() * 100), '別の時刻の気温なら 中央値': g.a2.median(), '30度以内% ': g.a2.apply(lambda s: (s < 30).mean() * 100), '温度傾度': g.G.median(), '風の傾き m/s/100km': g.gw.median()}).round(0).to_string())
    Z = R[R.d == 0]; s = lambda c: Z.groupby(c, observed=True).a.agg(['median', 'size']).round(0).T.to_string()
    print('ライン上'); print(s('ty')); print(s(pd.cut(Z.t.dt.hour, [-1, 5, 11, 17, 23]))); print(s(pd.cut(Z.G, [0, 15, 20, 30, 99]))); print(s(pd.cut(Z.gw, [0, 5, 10, 20, 99]))); print(s(pd.cut(Z.st, [0, 5, 10, 15, 40]))); print(Z.assign(la=pd.cut(Z.lat, [35, 35.5, 35.7, 35.9, 36.2, 37]), lo=pd.cut(Z.lon, [139, 139.5, 139.8, 140.1, 140.4, 141])).pivot_table(index='la', columns='lo', values='a', aggfunc=['median', 'size'], observed=True).round(0).sort_index(ascending=False).to_string())
