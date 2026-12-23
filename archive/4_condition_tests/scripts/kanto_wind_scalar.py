"""試し(2026-12-23 ユーザー「気温はスカラー、風はベクトル。工夫して等温線と風の等値線を重ねられないか」)。風を1つの数に直して、等温線との重なりを比べる。
前線ラインの両側20 km の風の平均ベクトルを Vc(寒気側)・Vw(暖気側)、気温の平均を Tc・Tw とする。
  気温の指数 τ = (T − Tc)/(Tw − Tc)。0 = 寒気、1 = 暖気
  A 今の成分(南風か東風)の1.0 m/s / B 同じ成分を、両側の平均で0〜1に直したもの / C 暖気の風らしさ σ = (V − Vc)·(Vw − Vc)/|Vw − Vc|²(風の差の向きへの射影。0 = 寒気側の風、1 = 暖気側の風)
  D 風向だけ = 暖気側の平均の風向との差の cos を、地点ごとに出して補間し(風速0は0)、両側の平均で0〜1に直したもの / E D に min(風速/|Vw|, 1) をかけたもの
比べる量: 前線ラインの上と両側10 km での、等温線と風の等値線の向きの違い(度)。τ = 0.5 の線(ラインから30 km 以内)から、風の0.5(A は1.0 m/s)の線までの距離(km)。余計な線 = 風のその線のうち、前線ラインから30 km より離れたところの長さ(km)
使い方: PYTHONPATH=.:<このフォルダ> python3 kanto_wind_scalar.py <hourly.pkl> <stations.csv> <data> <data/trial> <図.png>"""
import sys
import numpy as np, pandas as pd, contourpy
from multiprocessing import Pool
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_front_line_mid as FL, kanto_middle_line as MD
from kanto_line_weight_test import raw
from kanto_profile_events import is_boso
def con(Z, v):
    L = [FL.resample(p) for p in contourpy.contour_generator(K.GX[0], K.GY[:, 0], np.ma.masked_invalid(Z)).lines(v) if FL.length(p) >= 15]; return np.concatenate(L) if L else np.empty((0, 2))
def scal(T, V0, U0, m, ty):
    F, V, U = (K.interp(MD.xy, a, MD.mask) for a in (T, V0, U0)); fi = lambda Z: FL.RI(FL.AX, Z, bounds_error=False); s2 = lambda Z: [float(np.nanmean(fi(Z)((m['xy'] + s * 20 * m['wn'])[:, ::-1]))) for s in (-1, 1)]
    Tc, Tw = s2(F); vc, vw = s2(V); uc, uw = s2(U); W = V if ty == '南' else -U; n = lambda Z: (lambda c, w: (Z - c) / (w - c))(*s2(Z)); du, dv = uw - uc, vw - vc; sp = np.hypot(U0, V0); w = np.hypot(uw, vw); cs = np.where(sp > 0, (U0 * uw + V0 * vw) / np.maximum(sp, 1e-9) / w, np.where(sp == 0, 0, np.nan))
    return (F - Tc) / (Tw - Tc), {'A 成分 1.0 m/s': (W, 1.0), 'B 成分 0.5': (n(W), .5), 'C 暖気の風らしさ': (((U - uc) * du + (V - vc) * dv) / (du ** 2 + dv ** 2), .5), 'D 風向だけ': (n(K.interp(MD.xy, cs, MD.mask)), .5), 'E 風向×風速': (n(K.interp(MD.xy, cs * np.minimum(sp / w, 1), MD.mask)), .5)}, (uc, vc, uw, vw)
def one(z):
    t, ty = z; T, V0, U0 = raw(t); F, V, U = (K.interp(MD.xy, a, MD.mask) for a in (T, V0, U0)); o = []
    for m in FL.lines(F, V, U, MD.THR, types=ty):
        if is_boso(m['xy']): continue
        tau, S, _ = scal(T, V0, U0, m, m['ty']); P = con(tau, .5)
        if len(P): P = P[cKDTree(m['xy']).query(P)[0] <= 30]
        for sm in (0, 10):
            f0 = FL.Field(FL.smooth(tau, sm), FL.smooth(tau, sm))
            for k, (Z, lv) in S.items():
                Zs = FL.smooth(Z, sm); f = FL.Field(f0.F, Zs); a = []
                for d in (-10, 0, 10): r = (m['xy'][::4] + d * m['wn'][::4])[:, ::-1]; x, y, p, q = f.nx(r), f.ny(r), f.wx(r), f.wy(r); a.append(np.nanmedian(np.degrees(np.arccos(np.clip((x * p + y * q) / np.hypot(p, q) / np.hypot(x, y), -1, 1)))))
                C = con(Zs, lv); D = cKDTree(C).query(P)[0] if len(C) and len(P) else np.array([np.nan]); o.append((t, m['ty'], sm, k, *a, np.median(D), np.mean(D <= 10), (cKDTree(m['xy']).query(C)[0] > 30).sum() * FL.STEP if len(C) else 0.0))
    return o
if __name__ == '__main__':
    MD.setup(*sys.argv[1:4]); X = pd.read_csv(f'{sys.argv[4]}/speed_spans.csv', parse_dates=['start', 'end']); H = [(t, e.ty) for e in X.itertuples() for t in pd.date_range(e.start, e.end, freq='h')][::4]
    with Pool(4) as p: R = pd.DataFrame([r for o in p.imap(one, H, chunksize=10) for r in o], columns='t ty sm k 寒気側10km ライン上 暖気側10km 離れkm 10km以内 余計km'.split())
    print('時刻', len(H), '線', len(R) // 10)
    for by in (['sm', 'k'], ['sm', 'ty', 'k']): g = R.groupby(by); print(g[['寒気側10km', 'ライン上', '暖気側10km', '離れkm']].median().round(1).assign(割合10km以内=g['10km以内'].mean().round(2), 余計な線km=g['余計km'].mean().round(0)).to_string())
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams['font.family'] = 'IPAGothic'
    C = [('2009-12-30 20', '南', 6), ('2013-03-10 09', '南', 77), ('2023-12-21 07', '南', 326), ('2019-11-23 07', '東', 176)]; fig, ax = plt.subplots(2, 4, figsize=(21, 13)); g = lambda p: (p[:, 0] / K.KX + 140, p[:, 1] / K.KY + 36); lv = [.1, .3, .5, .7, .9]
    for j, (t, ty, no) in enumerate(C):
        t = pd.Timestamp(t + ':00'); T, V0, U0 = raw(t); F, V, U = (K.interp(MD.xy, q, MD.mask) for q in (T, V0, U0)); m = [m for m in FL.lines(F, V, U, MD.THR, types=ty) if not is_boso(m['xy'])][0]; tau, S, w = scal(T, V0, U0, m, ty); W = V if ty == '南' else -U
        for i, (Z, L, nm) in enumerate(((W, [.5, 1, 1.5, 3, 5], '今: ' + ('南風' if ty == '南' else '東風') + '成分 0.5・1・1.5・3・5 m/s'), (S['C 暖気の風らしさ'][0], lv, '暖気の風らしさ 0.1・0.3・0.5・0.7・0.9'))):
            a = ax[i, j]; a.pcolormesh(K.LON, K.LAT, tau, cmap='RdYlBu_r', vmin=-.3, vmax=1.3, alpha=.4, shading='nearest'); a.contour(K.LON, K.LAT, np.ma.masked_invalid(tau), levels=lv, colors='#a34700', linewidths=[.9, .9, 2.6, .9, .9]); a.contour(K.LON, K.LAT, np.ma.masked_invalid(Z), levels=L, colors='#1b7a3d', linewidths=[.9, 2.6 if i == 0 else .9, .9 if i == 0 else 2.6, .9, .9]); a.plot(*g(m['xy']), color='#111', lw=2.4)
            x, y = MD.xy[:, 0] / K.KX + 140, MD.xy[:, 1] / K.KY + 36; a.quiver(x, y, U0, V0, scale=130, width=.0032); a.set_title(f'No.{no} {t:%Y-%m-%d %H}時\n{nm}', fontsize=12); a.set_aspect(1 / np.cos(np.radians(36))); a.set_xlim(139.1, 140.95); a.set_ylim(35.0, 36.8); a.axis('off')
    fig.suptitle('茶 = 気温(寒気側0・暖気側1に直したもの、太線0.5)/ 緑 = 風 / 黒 = 今の前線ライン。上 = 今の成分、下 = 暖気の風らしさ', fontsize=16); fig.tight_layout(rect=(0, 0, 1, .97)); fig.savefig(sys.argv[5], dpi=85)
