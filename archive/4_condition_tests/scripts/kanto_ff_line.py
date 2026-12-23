"""試し(2026-12-23 ユーザー「(前線形成の帯は)これまでで一番滑らかかつ適切な位置に置かれている」)。前線形成の帯の峰(中心線)を前線ラインにする。
峰 = 前線形成 FF を暖気側への向き n(ならした気温の傾きの向き)に微分した ∂FF/∂n が 正→負 に変わる線(∂FF/∂n = 0 の等値線のうち、曲率が負の側)。そのうち FF >= fmin、温度傾度 上位20% 以上、20 km までの途切れはつなぎ、50 km 以上続く部分。並ぶ線は長いほうだけ。風の成分も型も使わない。
帯の気温 = 前線形成の帯(FF > 0)の気温を、FF と距離(幅 LG km のガウス)の重みで平均した気温 T*(場所ごと)。線 = ならした気温 − T* = 0 の等値線(等温線の形で、帯の真ん中を通る)。条件(FF >= fmin、温度傾度、つなぎ、50 km)は峰と同じ
比べる量: 曲がり = 10 km おきの点での向きの変わりの合計(度/100 km) / 等温線との角度 = 線と、ならした等温線のなす角 / 動き = 弱い風(2 m/s 未満)の向きをでたらめに変えたとき・すべての地点に誤差(0.7 m/s)を足したときの線の動き
使い方: PYTHONPATH=.:<このフォルダ> python3 kanto_ff_line.py <hourly.pkl> <stations.csv> <data> <data/trial> <間引き> <図.png>"""
import sys
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_front_line_mid as FL, kanto_middle_line as MD, kanto_wind_level_test as WL
from kanto_line_weight_test import raw
from kanto_profile_events import is_boso
fi = lambda Z: FL.RI(FL.AX, Z, bounds_error=False); gr = lambda Z: np.gradient(Z, K.DY, K.DX)
def frontogenesis(Fs, V, U):
    """ならした気温 Fs と、ならした風 V・U から [℃/100 km/時]"""
    Ty, Tx = gr(Fs); Uy, Ux = gr(U); Vy, Vx = gr(V); return -(Tx * Tx * Ux + Tx * Ty * (Vx + Uy) + Ty * Ty * Vy) / np.maximum(np.hypot(Tx, Ty), 1e-6) * 360
def ridge(F, V, U, fmin, thr, lmin=FL.L_MIN, hole=FL.HOLE):
    """[(線の点, 暖気側への単位ベクトル)] と FF の格子"""
    if np.isnan(F).all() or np.isnan(V).all(): return [], None
    Fs, Vs, Us = (FL.smooth(Z, FL.SIG) for Z in (F, V, U)); f = FL.Field(F, F); H = frontogenesis(Fs, Vs, Us); Ty, Tx = gr(Fs); g = np.hypot(Tx, Ty); nx, ny = Tx / g, Ty / g; d1 = lambda Z: (lambda q: q[1] * nx + q[0] * ny)(gr(Z)); Z = d1(H); R2 = fi(d1(Z)); h, a, b = fi(H), fi(nx), fi(ny); C = []
    for q in FL.contour(Z, 0.0, lmin, f):
        r = q[:, ::-1]; on = (np.nan_to_num(h(r), nan=-9) >= fmin) & (np.nan_to_num(f.G(r)) >= thr) & (np.nan_to_num(R2(r), nan=9) < 0)
        o = FL.bridge(q, on); C += [q[i:j] for i, j in FL.spans(o) if FL.length(q[i:j]) >= lmin]
    C.sort(key=lambda q: -FL.length(q)); seen = []; L = [q[i:j] for q in C for i, j in FL.apart(q, seen, lmin)]; return [(q, np.c_[a(q[:, ::-1]), b(q[:, ::-1])]) for q in L if not is_boso(q)], H
def band(F, V, U, fmin, thr, LG, lmin=FL.L_MIN, hole=FL.HOLE):
    if np.isnan(F).all() or np.isnan(V).all(): return [], None
    Fs, Vs, Us = (FL.smooth(Z, FL.SIG) for Z in (F, V, U)); f = FL.Field(F, F); H = frontogenesis(Fs, Vs, Us); Ty, Tx = gr(Fs); g = np.hypot(Tx, Ty); h, a, b = fi(H), fi(Tx / g), fi(Ty / g); w = np.nan_to_num(np.clip(H, 0, None)); G = lambda A: gaussian_filter(A, (LG / K.DY, LG / K.DX), mode='constant'); Z = Fs - G(w * np.nan_to_num(Fs)) / np.maximum(G(w), 1e-9); up = FL.Field(F, Z); C = []
    for q in FL.contour(Z, 0.0, lmin, f):
        r = q[:, ::-1]; on = (np.nan_to_num(h(r), nan=-9) >= fmin) & (np.nan_to_num(f.G(r)) >= thr) & up.at(q)[-1]; C += [q[i:j] for i, j in FL.spans(FL.bridge(q, on)) if FL.length(q[i:j]) >= lmin]
    C.sort(key=lambda q: -FL.length(q)); seen = []; L = [q[i:j] for q in C for i, j in FL.apart(q, seen, lmin)]; return [(q, np.c_[a(q[:, ::-1]), b(q[:, ::-1])]) for q in L if not is_boso(q)], H
def current(F, V, U, thr, ty): return [m['xy'] for m in FL.lines(F, V, U, thr, types=ty) if not is_boso(m['xy'])]
def bend(q):
    p = FL.resample(q, 10); a = np.unwrap(np.arctan2(*np.diff(p, axis=0).T[::-1])); return np.degrees(abs(np.diff(a)).sum()) / FL.length(q) * 100
def angle(q, a, b): d = np.gradient(q, axis=0); d /= np.hypot(*d.T)[:, None]; r = q[:, ::-1]; return np.nanmean(np.degrees(np.arcsin(np.clip(abs(d[:, 0] * a(r) + d[:, 1] * b(r)), 0, 1))))
CASE = [('今のライン', None), ('帯の峰 1以上', 1), ('帯の気温 幅30 1以上', (1, 30)), ('帯の気温 幅50 1以上', (1, 50)), ('帯の気温 幅50 0.5以上', (.5, 50)), ('帯の気温 幅50 2以上', (2, 50)), ('帯の気温 幅100 1以上', (1, 100))]
def one(z):
    t, ty = z; T, V0, U0 = raw(t); F = K.interp(MD.xy, T, MD.mask); gy, gx = gr(FL.smooth(F, FL.SIG)); g = np.hypot(gx, gy); a, b = fi(gx / g), fi(gy / g); W = lambda s: [K.interp(MD.xy, q, MD.mask) for q in s]; base = W((V0, U0)); sh = {}
    for md in ('dir', 'noise'): WL.MODE = md; sh[md] = [W(WL.shake([(V0, U0)], np.random.default_rng([t.year, t.month, t.day, t.hour, k]))[0]) for k in range(2)]
    o = []; draw = lambda w, fm: current(F, *w, MD.THR, ty) if fm is None else [q for q, _ in (band(F, *w, fm[0], MD.THR, fm[1]) if isinstance(fm, tuple) else ridge(F, *w, fm, MD.THR))[0]]; ref = draw(base, None)
    for n, fm in CASE:
        L = draw(base, fm); r = dict(t=t, ty=ty, n=n, 線あり=len(L) > 0, 本数=len(L) if L else np.nan, 長さ=sum(map(FL.length, L)) if L else np.nan, 曲がり=np.mean([bend(q) for q in L]) if L else np.nan, 角度=np.mean([angle(q, a, b) for q in L]) if L else np.nan)
        if L:
            P = np.concatenate(L); r['今との差'] = np.median(cKDTree(np.concatenate(ref)).query(P)[0]) if ref else np.nan
            for md in sh:
                S = [draw(w, fm) for w in sh[md]]; d = [cKDTree(np.concatenate(s)).query(P)[0] for s in S if s]; r[md + '10km超'] = np.mean(np.concatenate(d) > 10) if d else np.nan; r[md + '消える'] = np.mean([not s for s in S])
        o.append(r)
    return o
if __name__ == '__main__':
    MD.setup(*sys.argv[1:4]); X = pd.read_csv(f'{sys.argv[4]}/speed_spans.csv', parse_dates=['start', 'end']); H = [(t, e.ty) for e in X.itertuples() for t in pd.date_range(e.start, e.end, freq='h')][::int(sys.argv[5])]
    with Pool(4) as p: R = pd.DataFrame([r for o in p.imap_unordered(one, H, chunksize=4) for r in o])
    print('時刻', len(H)); q = ['線あり', '本数', '長さ', '曲がり', '角度', '今との差', 'dir10km超', 'dir消える', 'noise10km超', 'noise消える']
    for g, r in (('全部', R), ('南', R[R.ty == '南']), ('東', R[R.ty == '東'])):
        b = r.groupby('n'); T = b[q].mean(); T[['長さ', '曲がり', '角度', '今との差']] = b[['長さ', '曲がり', '角度', '今との差']].median(); T['曲がり300超'] = b.曲がり.apply(lambda x: (x.dropna() > 300).mean()); T[[c for c in T if c in ('線あり', '曲がり300超') or c[:3] in ('dir', 'noi')]] *= 100; print(g); print(T.loc[[c[0] for c in CASE]].round(1).to_string())
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from matplotlib.colors import ListedColormap; plt.rcParams['font.family'] = 'IPAGothic'
    C = [('2009-12-30 20', '南', 6), ('2013-03-10 09', '南', 77), ('2023-12-21 07', '南', 326), ('2019-11-23 07', '東', 176)]; E = pd.read_csv(f'{sys.argv[4]}/event_exclusions.csv', parse_dates=['start', 'end']).set_index('event')
    for i in (91, 147, 126, 256): e = E.loc[i]; C.append(((e.start + (e.end - e.start) // 2).floor('h').strftime('%Y-%m-%d %H'), e.ty, i))
    fig, ax = plt.subplots(2, 4, figsize=(20, 13)); g = lambda p: (p[:, 0] / K.KX + 140, p[:, 1] / K.KY + 36); x, y = g(MD.xy)
    for a, (t, ty, no) in zip(ax.flat, C):
        T, V0, U0 = raw(pd.Timestamp(t + ':00')); F, V, U = (K.interp(MD.xy, q, MD.mask) for q in (T, V0, U0)); L, Hf = band(F, V, U, 1, MD.THR, 50); a.pcolormesh(K.LON, K.LAT, np.where(Hf >= 1, Hf, np.nan), cmap='Purples', vmin=-1, vmax=11, alpha=.8, shading='nearest'); a.contour(K.LON, K.LAT, np.ma.masked_invalid(F), levels=np.arange(-10, 30, 1), colors='#a34700', linewidths=.6); a.quiver(x, y, U0, V0, scale=130, width=.0035)
        for q in current(F, V, U, MD.THR, ty): a.plot(*g(q), color='#111', lw=2, ls='--')
        for q, _ in L: a.plot(*g(q), color='#ff4f00', lw=3.4)
        a.set_aspect(1 / np.cos(np.radians(36))); a.set_xlim(139.1, 140.95); a.set_ylim(35.0, 36.8); a.axis('off'); a.set_title(f'No.{no} {t}時({ty}の型)', fontsize=13)
    fig.suptitle('オレンジ = 前線形成の帯の真ん中の気温の線 / 黒の破線 = 今の前線ライン / 紫 = 前線形成 / 茶 = 1℃ ごとの等温線', fontsize=16); fig.tight_layout(rect=(0, 0, 1, .97)); fig.savefig(sys.argv[6], dpi=80)
