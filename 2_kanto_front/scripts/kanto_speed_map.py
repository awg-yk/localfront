"""場所ごとの前線の移動速度の地図(明瞭な前線の事例(180事例)、時別値)。

kanto_speed.py と同じ事例・同じ前線の位置(延ばした線、2 kmおきの点)を使う。
【点ごとの速度】 時刻 t の線の各点から、t − W 時間の線の最も近い点を探し(W = 1 時間なら40 km以内、3 時間なら60 km以内)、
  その点での「冷たい側へ向かう向き」の移動距離を W で割る(前線に直角な速度、km/h)。
  正 = 冷たい側へ進んだ(暖かい空気が押し込んだ)、負 = 暖かい側へ戻った(冷たい空気が押し出した)。
  場所 = 2つの点の中点。W = 3 時間は、ゆっくりした前線で1時間の動きが格子の間隔(約5 km)と同じくらいでぶれるのを抑えるため。
【地図】 0.05°のセルごとに、そのセルを通った点の速度を集める。1つの事例の中では、まずセルごとに中央値をとり(長く留まった事例の
  重みが大きくなりすぎないように)、その事例ごとの値の中央値をセルの値とする。5事例以上が通ったセルだけを描く。
  描く量: (1) 速さ = |速度| の中央値 (2) 向き = 速度の中央値(正負) (3) 止まっている割合 = |速度| < 2 km/h の事例の割合
出力: <data>/speed_points_w{W}.csv.gz(点ごと)、<data>/speed_map_cells.csv(セルごと)、<figures>/speed_map.png
使い方: python3 kanto_speed_map.py <hourly.pkl> <stations.csv> <data> <figures> <地図画像の入ったフォルダ(viewer)>
"""
import sys, pickle, json, math
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import kanto_grid as K
import kanto_speed as KS
from kanto_common import load_stations

WINS = {1: 40.0, 3: 60.0}; NMIN_EV = 5; STOP = 2.0


def init(hp, sp, dp):
    KS.A = pickle.load(open(hp, 'rb')); S = load_stations(sp)
    KS.names = [n for n in S if n in KS.A]; KS.xy = K.station_xy(S, KS.names); KS.mask = K.make_mask(KS.xy)
    KS.THR = float(np.load(f'{dp}/nm_runs.npz')['thrs'][KS.K_THR])


def pts(a, b, dmax):
    """a(前の時刻)→b(後の時刻)の点ごとの移動。戻り値: 中点の座標(km)と、冷たい側へ向かう移動(km)"""
    ok = np.isfinite(a['n']).all(1)
    if ok.sum() < KS.NMIN: return None
    d, j = cKDTree(a['P'][ok]).query(b['P'], distance_upper_bound=dmax); m = np.isfinite(d)
    if m.sum() < KS.NMIN: return None
    pa, pb, nn = a['P'][ok][j[m]], b['P'][m], a['n'][ok][j[m]]
    return (pa + pb) / 2, -((pb - pa) * nn).sum(1)


def one(arg):
    e, a, b = arg
    hrs = pd.date_range(a, b, freq='h'); st = {t: KS.hour_state(t) for t in hrs}
    out = []
    for W, dmax in WINS.items():
        for t0, t1 in zip(hrs[:-W], hrs[W:]):
            if not (st[t0] and st[t1]): continue
            r = pts(st[t0], st[t1], dmax)
            if r is None: continue
            mid, disp = r
            out.append(pd.DataFrame(dict(event=e, W=W, t=t1, lon=np.round(mid[:, 0] / K.KX + 140, 4), lat=np.round(mid[:, 1] / K.KY + 36, 4),
                                         v=np.round(disp / W, 2))))
    return pd.concat(out) if out else None


if __name__ == '__main__':
    HP, SP, D, Fg, VW = sys.argv[1:6]
    sp = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end'])
    with Pool(None, initializer=init, initargs=(HP, SP, D)) as p:
        res = [r for r in p.imap(one, [(int(r.event), r.start, r.end) for r in sp.itertuples()]) if r is not None]
    P = pd.concat(res, ignore_index=True)
    for W in WINS: P[P.W == W].drop(columns='W').to_csv(f'{D}/speed_points_w{W}.csv.gz', index=False)
    # セルごと: 事例ごとに中央値 → 事例の中央値
    P['clat'] = (np.round(P.lat / 0.05) * 0.05).round(2); P['clon'] = (np.round(P.lon / 0.05) * 0.05).round(2)
    E = P.groupby(['W', 'clat', 'clon', 'event']).v.median().reset_index()
    E['a'] = E.v.abs(); E['stop'] = E.a < STOP
    C = E.groupby(['W', 'clat', 'clon']).agg(n_events=('event', 'size'), speed=('a', 'median'), signed=('v', 'median'),
                                             stop_share=('stop', 'mean')).reset_index()
    C = C[C.n_events >= NMIN_EV]; C[['speed', 'signed']] = C[['speed', 'signed']].round(2); C['stop_share'] = (C.stop_share * 100).round(0)
    C.to_csv(f'{D}/speed_map_cells.csv', index=False)
    print(len(P), 'points;', C.groupby('W').size().to_dict(), 'cells')
    print(C.groupby('W')[['speed', 'signed', 'stop_share']].describe().round(2).T.to_string())

    # 図: 3時間の窓で、速さ・向き・止まっている割合の3枚
    meta = json.load(open(f'{VW}/events.json')); img = plt.imread(f'{VW}/map.jpg'); Z = 2 ** meta['zoom']
    px = lambda lon: ((lon + 180) / 360 * Z - meta['tx0']) * 256
    py = lambda lat: ((1 - np.log(np.tan(np.radians(lat)) + 1 / np.cos(np.radians(lat))) / math.pi) / 2 * Z - meta['ty0']) * 256
    c = C[C.W == 3]
    x0, x1 = px(c.clon.min() - 0.15), px(c.clon.max() + 0.15); y0, y1 = py(c.clat.max() + 0.12), py(c.clat.min() - 0.12)
    fig, axs = plt.subplots(1, 3, figsize=(18, 7.6))
    spec = [('speed', 'Speed of the front (median |v|, km/h)', 'Blues', 0, 6),
            ('signed', 'Direction (median v, km/h)\n+ toward cold side (warm air pushes in) / - toward warm side', 'RdBu_r', -4, 4),
            ('stop_share', 'Share of events stalled here (|v| < 2 km/h, %)', 'Purples', 0, 100)]
    for ax, (col, ttl, cm, lo, hi) in zip(axs, spec):
        ax.imshow(img, extent=(0, img.shape[1], img.shape[0], 0), alpha=0.5, cmap='gray')
        cmap = plt.get_cmap(cm); norm = plt.Normalize(lo, hi)
        for r in c.itertuples():
            xa, xb = px(r.clon - 0.025), px(r.clon + 0.025); ya, yb = py(r.clat + 0.025), py(r.clat - 0.025)
            ax.add_patch(plt.Rectangle((xa, ya), xb - xa, yb - ya, color=cmap(norm(getattr(r, col))), alpha=0.85, lw=0))
        ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(ttl, fontsize=11)
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.7)
    fig.suptitle(f'Local front speed, {sp.event.nunique()} clear events (hourly AMeDAS, 3-h displacement), cells with >= {NMIN_EV} events', fontsize=13)
    fig.tight_layout(); fig.savefig(f'{Fg}/3_speed/speed_map.png', dpi=110)
    print('saved')
