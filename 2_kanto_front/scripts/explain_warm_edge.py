"""線を傾度帯(前線帯)の真ん中に引くか、暖気側の縁に引くかの説明図(2026-12-29、ユーザーの指摘)。
左: 今の線を横切る断面の平均(事例の全時刻の中央値)。温度の傾きと、線に向かって吹く風。
右: 位置と幅が分かっている作り物の前線(寒気8 ℃・暖気16 ℃)を60地点で測り、同じ補間とならしをしたとき、真ん中と縁がどこに出るか。
縁 = 傾きが極大の所から暖かい側へ、傾きが一番急に小さくなる所(前線解析の TFP の最大)。
使い方: python3 explain_warm_edge.py <hourly.pkl> <地点.csv> <data> <出力.png>"""
import sys, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator as RI
from kanto_common import load_stations
import kanto_grid as K, kanto_front_line as FL
HP, SPT, DD, OUT = sys.argv[1:5]; D = np.arange(-40, 61, 2.5); CEN = np.array([-10., -35.]); WID = (0, 5, 10, 20, 30)
X = pd.read_csv(f'{DD}/event_exclusions.csv', parse_dates=['start', 'end']); X = X[X.excluded.isna()]; PK = FL.picks(DD); IX = pd.DatetimeIndex(sorted({t for a, b in zip(X.start, X.end) for t in pd.date_range(a, b, freq='h')} & set(PK)))
P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = K.station_xy(S, N); mask = K.make_mask(xy); g = lambda k: np.array([P[n][k][~P[n].index.duplicated()].reindex(IX).values for n in N], float).T; T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); del P; V, U = np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd))


def cut(q, n): return (q[:, None] + n[:, None] * D[None, :, None])[..., ::-1]
def prof(t, q, n): return np.gradient(RI(FL.AX, t, bounds_error=False)(cut(q, n)), 2.5, axis=1) * 10      # ℃/10 km


def edge(g):
    """断面(行 = 線の点)ごとの、(傾きの極大の位置、暖気側の縁の位置)km"""
    o = []
    for r in g:
        i0 = np.flatnonzero(abs(D) <= 15)
        if np.isnan(r[i0]).any(): continue
        i = j = i0[np.argmax(r[i0])]; d = -np.gradient(r)
        while j + 1 < len(D) and d[j + 1] >= d[j]: j += 1
        if j + 1 < len(D) and np.isfinite(d[j + 1]): o.append((D[i], D[j]))
    return np.array(o).reshape(-1, 2)


def real(i):
    G = [K.interp(xy, z[i], mask) for z in (T, V, U)]; L = FL.lines(*G, 0.0, pick=PK[IX[i]])
    if not L: return None
    q, n = L[0]['xy'], L[0]['wn']; t = FL.smooth(G[0], FL.SIG); c = cut(q, n); w = RI(FL.AX, G[2], bounds_error=False)(c) * n[:, None, 0] + RI(FL.AX, G[1], bounds_error=False)(c) * n[:, None, 1]; e = edge(prof(t, q, n))
    return np.nanmean(prof(t, q, n), 0), -np.nanmean(w, 0), np.median(e, 0) if len(e) else [np.nan] * 2


def synth(a):
    ang, o, w = a; n = np.array([np.sin(ang), -np.cos(ang)]); u = np.array([n[1], -n[0]]); s = xy @ n - CEN @ n - o; t = np.interp(s, [-w / 2, w / 2], [8, 16.]) if w else np.where(s > 0, 16., 8.); q = CEN + n * o + np.arange(-60, 61, 2.5)[:, None] * u; return w, edge(prof(FL.smooth(K.interp(xy, t, mask), FL.SIG), q, np.tile(n, (len(q), 1))))


if __name__ == '__main__':
    with Pool(4) as p: R = [r for r in p.map(real, range(len(IX)), chunksize=16) if r]; Z = p.map(synth, [(np.radians(a), o, w) for a in (-20, 0, 20, 45, 70) for o in np.arange(-20, 21, 4) for w in WID])
    gm, wm = np.nanmedian([r[0] for r in R], 0), np.nanmedian([r[1] for r in R], 0); e = np.array([r[2] for r in R], float); E = {w: np.concatenate([z[1] for z in Z if z[0] == w]) for w in WID}
    print('時刻', len(R), '線から 真ん中・縁(中央値)', np.nanmedian(e, 0), '縁 25-75%', np.nanpercentile(e[:, 1], [25, 75]), '真ん中→縁', np.nanmedian(e[:, 1] - e[:, 0])); [print('本当の幅', w, '真ん中', np.percentile(z[:, 0], [25, 50, 75]), '縁', np.percentile(z[:, 1], [25, 50, 75])) for w, z in E.items()]
    plt.rcParams.update({'font.family': 'IPAPGothic', 'font.size': 14, 'axes.edgecolor': '#b5b5b5', 'xtick.color': '#555', 'ytick.color': '#555', 'axes.spines.top': False, 'axes.spines.right': False}); BL, OR = '#257de0', '#c2410c'
    fig = plt.figure(figsize=(15, 8)); a, b = fig.add_axes([.055, .50, .41, .31]), fig.add_axes([.055, .10, .41, .31]); c = fig.add_axes([.56, .10, .42, .71]); m = np.nanmedian(e[:, 1])
    a.plot(D, gm, color='#191919', lw=2.5); a.set_ylabel('温度の傾き\n(℃/10 km)'); a.set_title(f'今の線を横切る断面(268事例、{len(R):,}時刻の中央値)', loc='left', fontsize=15); a.set_ylim(-.2, 2.9); b.plot(D, wm, color='#1F4E79', lw=2.5); b.set_ylabel('寒気側へ向かう\n風の成分(m/s)'); b.set_xlabel('線からの距離(km)。左 = 寒気側、右 = 暖気側')
    for x in (a, b): x.axvline(0, color=BL, lw=2.2); x.axvline(m, color=OR, lw=2.2, ls=(0, (5, 3))); x.set_xlim(-40, 60); x.grid(axis='y', color='#ececec', lw=.8); x.set_axisbelow(True)
    a.text(-1, 2.72, '今の線', ha='right', fontsize=14); a.text(m + 1, 2.72, f'縁(+{m:.0f} km)', fontsize=14)
    y = np.arange(len(WID)); c.barh(y, WID, left=[-w / 2 for w in WID], height=.5, color='#e3e3e3'); c.scatter([w / 2 for w in WID], y, marker='|', s=900, color='#191919', lw=3, zorder=3)
    for k, (col, dy) in enumerate(((BL, .0), (OR, .0))):
        for i, w in enumerate(WID): l, h, u = np.percentile(E[w][:, k], [25, 50, 75]); c.plot([l, u], [i + dy] * 2, color=col, lw=3, zorder=4); c.scatter(h, i + dy, s=130, color=col, edgecolor='white', lw=1.5, zorder=5)
    c.set_yticks(y, [f'{w} km' if w else '0 km\n(段差)' for w in WID]); c.set_ylim(len(WID) - .4, -.85); c.set_xlim(-20, 24); c.set_ylabel('作り物の前線帯の、本当の幅'); c.set_xlabel('本当の前線帯の真ん中からの距離(km)。右 = 暖気側'); c.grid(axis='x', color='#ececec', lw=.8); c.set_axisbelow(True); c.set_title('作り物の前線を60地点で測ると、どこに出るか', loc='left', fontsize=15); c.text(0, -.5, '測った真ん中', color='#191919', ha='center', fontsize=13); c.text(12.5, -.5, '測った縁', color='#191919', ha='center', fontsize=13); c.annotate('本当の縁', (0, 0), xytext=(-13, .02), fontsize=13, va='center', arrowprops=dict(arrowstyle='-', color='#888')); c.text(0, 4.42, '灰色 = 本当の前線帯、黒の縦棒 = 本当の縁、丸 = 中央値、横線 = 半分が入る範囲', ha='center', fontsize=12, color='#555')
    fig.text(.02, .94, '今の観測の間隔では、縁は前線帯の幅にかかわらず約12 km 暖気側に出る。真ん中は正しく出る', fontsize=20, color='#191919'); fig.text(.02, .895, '縁 = 温度の傾きが、暖気側で一番急に小さくなる所', fontsize=13, color='#555'); fig.savefig(OUT, dpi=110, facecolor='white')
