"""天気図の時刻(9時・21時 JST)に検出していた前線ラインと、天気図に描かれた前線の位置を比べる。
gap = 検出したラインの各点から、天気図の一番近い前線までの距離の中央値(km)。angle = ラインと、その近くの天気図の前線の向きの差(度)。
使い方: python3 synoptic_chart_match.py <hourly.pkl> <stations.csv> <data> <天気図jpgのフォルダ>
出力: data/synoptic_chart_match.csv
"""
import sys, os
import numpy as np, pandas as pd
from multiprocessing import Pool
from PIL import Image
from scipy.spatial import cKDTree
D, J = sys.argv[3:5]; F = {f[3:13]: f for f in os.listdir(J)}
import kanto_grid as KG, kanto_speed as KS, kanto_speed_map as M0
K = 2214.0; Y0 = 815 - K * np.tan(np.radians(30))


def axis(p):
    q = p - p.mean(0); w, v = np.linalg.eigh(q.T @ q); return np.degrees(np.arctan2(v[1, -1], v[0, -1])) % 180


def one(a):
    e, j, h = a; o = dict(event=e, jst=j, gap=np.nan, angle=np.nan, kind='')
    s = KS.hour_state(pd.Timestamp(j))
    if s is None: return o
    P = np.asarray(s['P'], float)
    im = np.asarray(Image.open(f'{J}/{F[h]}').convert('RGB')).astype(int); R, G, B = im[..., 0], im[..., 1], im[..., 2]
    M = {'寒冷': (B > 170) & (R < 90) & (G < 90), '温暖': (R > 200) & (G < 70) & (B < 70), '閉塞': (R > 190) & (B > 190) & (G < 110)}; Q, T = [], []
    for k, m in M.items():
        y, x = np.nonzero(m); r = np.hypot(x - 935, y - Y0); la = 90 - 2 * np.degrees(np.arctan(r / K)); lo = 140 + np.degrees(np.arctan2(x - 935, y - Y0))
        g = (la > 25) & (la < 47) & (lo > 128) & (lo < 152); Q.append(np.c_[lo[g] * KG.KX, la[g] * KG.KY]); T += [k] * g.sum()
    Q = np.vstack(Q); T = np.array(T)
    if len(Q) < 30: return o
    P = P + [140 * KG.KX, 36 * KG.KY]
    d, i = cKDTree(Q).query(P); o['gap'] = round(float(np.median(d))); n = Q[np.hypot(*(Q - np.median(P, 0)).T) < max(np.median(d) + 80, 100)]
    if len(n) > 30: x = abs(axis(P) - axis(n)); o['angle'] = round(min(x, 180 - x))
    o['kind'] = pd.Series(T[i]).mode()[0]; return o


if __name__ == '__main__':
    X = pd.read_csv(f'{D}/synoptic_chart_distance.csv', dtype={'chart': str}); x = X[X.during & X.chart.notna()]
    with Pool(None, initializer=M0.init, initargs=tuple(sys.argv[1:4])) as p: M = pd.DataFrame(p.map(one, list(zip(x.event, x.jst, x.chart))))
    M.to_csv(f'{D}/synoptic_chart_match.csv', index=False); print(len(M), M.gap.describe().round(0).to_dict()); print(M.sort_values('gap').head(60).to_string())
