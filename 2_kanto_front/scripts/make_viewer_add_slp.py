"""事例ビューアの各事例 JSON(ev_<No>.json)の毎時のコマに、海面気圧の等圧線を加える。

海面気圧: 気象官署13地点(水戸・つくば・宇都宮・前橋・熊谷・秩父・東京・銚子・千葉・勝浦・館山・横浜・三宅島)の時別値
  (slp_hourly.csv.gz、品質が正常の値だけ)。奥日光は値がないので使わない。
補間: 薄板スプライン(気温の補間と同じ考え方。平面 + なめらかなずれ)で 0.02° の格子に補間し、1 hPa ごとの等値線を引く。
  観測点の外側は当てにならないので、13地点を囲む多角形(凸包)の内側と、その外側 20 km までだけ描く。9地点以上ないコマは描かない。
  天気図(4 hPa ごと)よりずっと細かい間隔なので、関東の中の小さな気圧の差(尾根や谷)も見える。ただし観測点は13しかなく、
  海の上や山地の気圧は補間による推定。
各コマに pr = [{v: 気圧(hPa), p: [[経度, 緯度], …]}, …] と ps = [各地点の海面気圧(0.1 hPa 単位、無ければ null)] を加え、
events.json に気圧の地点(slp_st)を書く。ほかの項目はそのまま。
使い方: python3 make_viewer_add_slp.py <data> <viewer> [事例の番号をカンマ区切り(省略するとすべて)]
"""
import sys, json, glob
import numpy as np, pandas as pd
from scipy.interpolate import RBFInterpolator
from scipy.spatial import Delaunay, ConvexHull
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

D, O = sys.argv[1:3]
ST = {'水戸': (36.380, 140.467), 'つくば（館野）': (36.057, 140.125), '宇都宮': (36.548, 139.868), '前橋': (36.405, 139.060),
      '熊谷': (36.150, 139.380), '秩父': (35.992, 139.077), '東京': (35.692, 139.750), '銚子': (35.738, 140.857),
      '千葉': (35.602, 140.103), '勝浦': (35.150, 140.320), '館山': (34.987, 139.865), '横浜': (35.438, 139.652),
      '三宅島': (34.119, 139.521)}
names = list(ST)
KX = 111.2 * np.cos(np.radians(36)); KY = 111.2
lat = np.array([ST[n][0] for n in names]); lon = np.array([ST[n][1] for n in names])
xy = np.c_[(lon - 140) * KX, (lat - 36) * KY]
P = pd.read_csv(f'{D}/slp_hourly.csv.gz', parse_dates=['time'], index_col='time')[names]

GL = np.arange(139.0, 141.0001, 0.02); GA = np.arange(34.9, 37.2001, 0.02)
LO, LA = np.meshgrid(GL, GA); gxy = np.c_[((LO - 140) * KX).ravel(), ((LA - 36) * KY).ravel()]
BUF = 20.0


def inside(pts, use):
    """使う地点の凸包の内側か、凸包から BUF km 以内か。"""
    h = ConvexHull(pts[use]); eq = h.equations                 # a·x + b·y + c <= 0 が内側(a, b は単位ベクトル)
    d = (gxy @ eq[:, :2].T + eq[:, 2]).max(axis=1)             # 凸包の外側への距離のおおよそ(内側は負)
    return d <= BUF


def isobars(t):
    v = P.loc[t].values if t in P.index else np.full(len(names), np.nan)
    use = np.isfinite(v)
    ps = [None if not np.isfinite(x) else int(round(x * 10)) for x in v]
    if use.sum() < 9: return [], ps
    f = RBFInterpolator(xy[use], v[use], kernel='thin_plate_spline', smoothing=0.0)
    Z = f(gxy); Z[~inside(xy, use)] = np.nan; Z = Z.reshape(LO.shape)
    lv = np.arange(np.floor(np.nanmin(Z)), np.ceil(np.nanmax(Z)) + 1, 1.0)
    out = []
    if len(lv) < 1: return out, ps
    fig = plt.figure(); cs = plt.contour(GL, GA, Z, levels=lv)
    for k, segs in enumerate(cs.allsegs):
        for s in segs:
            if len(s) < 3: continue
            s = s[::2] if len(s) > 6 else s
            out.append(dict(v=int(cs.levels[k]), p=[[round(a, 3), round(b, 3)] for a, b in s]))
    plt.close(fig)
    return out, ps


meta = json.load(open(f'{O}/events.json'))
meta['slp_st'] = [dict(n=n.replace('（館野）', ''), lon=ST[n][1], lat=ST[n][0]) for n in names]
nf = nl = 0
ONLY = {int(x) for x in sys.argv[3].split(',')} if len(sys.argv) > 3 else None   # 番号を指定すると、その事例だけ書き直す
for e in meta['events']:
    if ONLY and e['id'] not in ONLY: continue
    fn = f'{O}/ev_{e["id"]}.json'; j = json.load(open(fn))
    for fr in j['frames']:
        fr['pr'], fr['ps'] = isobars(pd.Timestamp(fr['t'])); nf += 1; nl += bool(fr['pr'])
    json.dump(j, open(fn, 'w'), separators=(',', ':'), allow_nan=False)
json.dump(meta, open(f'{O}/events.json', 'w'), ensure_ascii=False, separators=(',', ':'))
print(f'事例 {len(meta["events"])}  コマ {nf}  等圧線のあるコマ {nl}')
