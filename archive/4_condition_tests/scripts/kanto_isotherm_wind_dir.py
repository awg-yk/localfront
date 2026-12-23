"""試し(2026-12-23 ユーザー「同じ等温線の間で風向を比べる。寒気側だとばらばら、暖気側だとおおむねそろう」)。
1. 60地点を、前線の真ん中の気温(目印の風1.0 m/s の線から両側20 km の気温の平均)からの差で2℃ごとの帯に分け、帯の中の風向のそろい方 C = 地点どうしの風向の差の cos の平均(1 = 全部同じ、0 = ばらばら。地点数の影響を受けない)を時刻ごとに出す。
2. 境目の気温 T0 = 目印の線から60 km 以内の地点を気温で2つに分けたとき、「暖かい側なのにそろっていない地点」と「寒い側なのにそろっている地点」の数が一番少なくなる気温(同数の区間が並ぶときは真ん中)。
   そろっている = 風速1 m/s 以上で、暖気側の地点の平均の風向から45°以内。
3. 前線ライン = 10 km でならした気温の T0 の等温線(風の等値線は、目印にだけ使う)。
線の比べ方は kanto_line_weight_test.py と同じ。
使い方: PYTHONPATH=.:<このフォルダ> python3 kanto_isotherm_wind_dir.py <hourly.pkl> <stations.csv> <data> <data/trial> <図.png>"""
import sys
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_front_line_mid as FL, kanto_middle_line as MD
from kanto_line_weight_test import raw, bump
from kanto_profile_events import is_boso
MIDT = FL.base_temp; OLD, NEW, ISO = (.5, 0, 0, 0, 8), (.5, 20, 10, 20, 20), (1, 20, 10, 20, 20); NAME = {'今': (OLD, 0), '青(両側の真ん中・ならす)': (NEW, 0), '風向の境目の等温線': (ISO, 1), '風向の境目 + 風の線の真ん中': (NEW, 1)}; ST = {}
def split(T, V, U, near, tm):
    """(T0, 間違いの数, 地点数, 暖気側の平均の向き)"""
    s = np.hypot(U, V); ok = near & np.isfinite(T) & np.isfinite(s); w = ok & (T > tm) & (s >= 1)
    if w.sum() < 3: return tm, np.nan, ok.sum(), None
    m = np.array([np.mean(U[w] / s[w]), np.mean(V[w] / s[w])]); m /= np.hypot(*m)
    for _ in range(3):
        al = (s >= 1) & ((U * m[0] + V * m[1]) >= np.cos(np.pi / 4) * s); t, a = T[ok], al[ok]; c = np.unique(t); c = (c[1:] + c[:-1]) / 2; e = np.array([((t > x) & ~a).sum() + ((t <= x) & a).sum() for x in c]); b = np.flatnonzero(e == e.min()); j = b[np.argmin(np.abs(c[b] - np.median(c[b])))]; T0 = c[j]; w = ok & (T > T0) & (s >= 1)
        if w.sum() < 3: break
        n = np.array([np.mean(U[w] / s[w]), np.mean(V[w] / s[w])]); m = n / np.hypot(*n)
    return T0, e.min(), ok.sum(), m
def by_dir(f, q):
    T, V, U = ST['v']; return split(T, V, U, cKDTree(q).query(MD.xy)[0] <= 60, MIDT(f, q))[0]
def setp(p, d): FL.WT, FL.T_SIDE, FL.SIG, FL.HOLE, FL.GAP = p; FL.base_temp = by_dir if d else MIDT
def one(z):
    t, ty = z; T, V0, U0 = raw(t); ST['v'] = (T, V0, U0); F, V, U = (K.interp(MD.xy, a, MD.mask) for a in (T, V0, U0)); o, b, z = [], [], []
    for k in ty:
        W = V if k == '南' else -U; fm = MD.fields(F, W); setp(NEW, 0); B = FL.wind_lines(FL.Field(F, W), MD.THR)
        if B:
            q = max(B, key=lambda x: FL.length(x[0]))[0]; tm = MIDT(FL.Field(F, W), q); s = np.hypot(U0, V0)
            for i, lo in enumerate(range(-8, 8, 2)):
                g = np.isfinite(s) & (s > 0) & (T - tm >= lo) & (T - tm < lo + 2); n = g.sum()
                if n >= 3: x = np.c_[U0[g], V0[g]] / s[g][:, None]; b.append((t, lo, ((x.sum(0) ** 2).sum() - n) / n / (n - 1), n, np.median(s[g])))
            T0, e, n, _ = split(T, V0, U0, cKDTree(q).query(MD.xy)[0] <= 60, tm); z.append((t, k, tm, T0, e, n))
        for nm, (p, d) in NAME.items():
            setp(p, d); c = 0
            for m in FL.lines(F, V, U, MD.THR, types=k):
                if is_boso(m['xy']): continue
                c += 1; q = m['xy']; dd, i = cKDTree(q).query(MD.xy); D = ((MD.xy - q[i]) * m['wn'][i]).sum(1); s = np.hypot(U0, V0); nr = (dd <= 40) & (np.abs(D) > .8 * dd) & np.isfinite(s) & np.isfinite(T); w = nr & (D > 0) & (s >= 1); u = np.array([np.mean(U0[w] / s[w]), np.mean(V0[w] / s[w])]) if w.any() else np.zeros(2); u /= max(np.hypot(*u), 1e-9); al = (s >= 1) & (U0 * u[0] + V0 * u[1] >= np.cos(np.pi / 4) * s)
                o.append((t, nm) + MD.measure(q, fm) + (bump(q), (nr & (D > 0) & ~al).sum(), (nr & (D > 0)).sum(), (nr & (D < 0) & al).sum(), (nr & (D < 0)).sum()))
            o.append((t, nm) + (np.nan,) * 6 + (c, 0, 0, 0, 0))
    return o, b, z
if __name__ == '__main__':
    MD.setup(*sys.argv[1:4]); X = pd.read_csv(f'{sys.argv[4]}/speed_spans.csv', parse_dates=['start', 'end']); H = [(t, e.ty) for e in X.itertuples() for t in pd.date_range(e.start, e.end, freq='h')][::4]
    with Pool(4) as p: Q = list(p.imap(one, H, chunksize=10))
    b = pd.DataFrame([r for x in Q for r in x[1]], columns='t lo C n ws'.split()); g = b.groupby('lo'); print('時刻', len(H)); print('帯(前線の真ん中の気温からの差 ℃)ごと'); print(pd.DataFrame({'そろい方 C 中央値': g.C.median(), '下位25%': g.C.quantile(.25), '上位25%': g.C.quantile(.75), '風速': g.ws.median(), '地点数': g.n.median(), '時刻': g.size()}).round(2).to_string())
    z = pd.DataFrame([r for x in Q for r in x[2]], columns='t k tm T0 e n'.split()); print('境目の気温 − 真ん中の気温', (z['T0'] - z.tm).quantile([.1, .25, .5, .75, .9]).round(1).tolist(), '合わない地点の割合 中央値', (z.e / z.n).median().round(3))
    R = pd.DataFrame([r for x in Q for r in x[0]], columns='t nm cT cW rT rW bend len bump wx wn cx cn'.split()); n = R[R.len.isna()].groupby('nm').bump.apply(lambda q: (q > 0).mean()); g = R.dropna().groupby('nm'); print(g[['cT', 'cW', 'bend', 'len', 'bump']].median().round(2).assign(こぶ8km超=g.bump.apply(lambda q: (q > 8).mean()).round(3), 線=g.size(), ある=n.round(3), 暖気側でそろわない=(g.wx.sum() / g.wn.sum()).round(3), 寒気側でそろう=(g.cx.sum() / g.cn.sum()).round(3)).reindex(list(NAME)).to_string())
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams['font.family'] = 'IPAGothic'; r = np.random.default_rng(5); C = [(pd.Timestamp('2009-12-30 20:00'), '南', 6), (pd.Timestamp('2023-12-21 07:00'), '南', 326)]
    for i in r.permutation(len(X))[:8]: e = X.iloc[i]; h = pd.date_range(e.start, e.end, freq='h'); C.append((h[r.integers(len(h))], e.ty, int(e.event)))
    fig, ax = plt.subplots(2, 5, figsize=(24, 11.6)); g = lambda p: (p[:, 0] / K.KX + 140, p[:, 1] / K.KY + 36)
    for a, (t, ty, no) in zip(ax.flat, C):
        T, V0, U0 = raw(t); ST['v'] = (T, V0, U0); F, V, U = (K.interp(MD.xy, q, MD.mask) for q in (T, V0, U0)); a.pcolormesh(K.LON, K.LAT, F, cmap='RdYlBu_r', alpha=.4, shading='nearest'); a.contour(K.LON, K.LAT, np.ma.masked_invalid(F), levels=np.arange(-10, 30), colors='#a34700', linewidths=.7)
        x, y = MD.xy[:, 0] / K.KX + 140, MD.xy[:, 1] / K.KY + 36; s = np.hypot(U0, V0); q = s >= 1; a.quiver(x[q], y[q], (U0 / s)[q], (V0 / s)[q], scale=22, width=.0045); a.plot(x[~q], y[~q], 'o', ms=3, color='#666')
        for nm, c, lw in (('今', '#111', 1.8), ('青(両側の真ん中・ならす)', '#1565c0', 3.6), ('風向の境目の等温線', '#d81b60', 2.6)):
            setp(*NAME[nm]); [a.plot(*g(m['xy']), color=c, lw=lw) for m in FL.lines(F, V, U, MD.THR, types=ty) if not is_boso(m['xy'])]
        a.set_title(f'No.{no} {ty} {t:%Y-%m-%d %H}時', fontsize=13); a.set_aspect(1 / np.cos(np.radians(36))); a.set_xlim(139.1, 140.95); a.set_ylim(35.0, 36.8); a.axis('off')
    fig.suptitle('黒 = 今 / 青 = 両側の気温の真ん中 + 風の線・ならす / 赤 = 風向がそろう・ばらばらの境目の等温線 / 矢印 = 風向だけ(長さは同じ。1 m/s未満は点)', fontsize=16); fig.tight_layout(); fig.savefig(sys.argv[5], dpi=80)
