"""試し(2026-12-23、ユーザー「山の稜線に沿った線を減らしたい」): 線ごとの決まりを1つ加えて、検出をやり直して比べる。
  地形 = 線の点(格子)の半分以上が、北・西の山(標高を2 km でならして200 m 以上、1500 km² 以上のかたまり)から15 km 以内なら使わない
  熊谷の側 = 熊谷が線の暖かい側にあるなら使わない(熊谷に一番近い線の格子からの向きと、線の暖かい側への単位ベクトルの平均の内積 > 0)
  熊谷の気温 = 熊谷の気温が、線の上の気温の平均より高いなら使わない
使い方(2_kanto_front/scripts で): PYTHONPATH=. python3 ../../archive/4_condition_tests/scripts/kanto_mountain_foot_test.py <hourly.pkl> <stations.csv> <data> <山までの距離 dist.npz> <viewer>"""
import sys, json, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.interpolate import RBFInterpolator
import kanto_grid as K, kanto_profile_events as PE
from kanto_common import load_stations
from kanto_profile_runs import flags
from kanto_profile_eval import truth, hit, events
D = sys.argv[3]; f = flags(D); miss = PE.missing(D); out = (f.index >= PE.GAP[0]) & (f.index <= PE.GAP[1]); R = pd.read_csv(f'{D}/profile_runs.csv.gz', parse_dates=['t'])
z = np.load(f'{D}/profile_runs_cells.npz'); off = np.r_[0, np.cumsum(z['n'])]; ok = PE.shape_ok(f).values & ~out; good_t = set(f.index[ok]); SEL = {t: PE.front_lines(D, t)[3] for t in PE.LINE}
Q = np.array([q for q in sorted(set(SEL['南']) | set(SEL['東'])) if R.t.iloc[q] in good_t]); A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); names = [n for n in S if n in A]
xy = np.array([((S[n][1] - 140) * K.KX, (S[n][0] - 36) * K.KY) for n in names]); z_cells = z['cells']
KU = np.array([(139.38 - 140) * K.KX, (36.15 - 36) * K.KY]); H = sorted(set(R.t.iloc[Q])); TT = pd.DataFrame({n: A[n].temp.reindex(H) for n in names}); gx, gy = K.GX.ravel(), K.GY.ravel()


BY = {}
for q in Q: BY.setdefault(R.t.iloc[q], []).append(q)


def field(ts):
    """線の格子だけで、気温を補間して平均する"""
    o = {}
    for t in ts:
        v = TT.loc[t].values; m = np.isfinite(v); c = np.unique(np.concatenate([z_cells[off[q]:off[q + 1]] for q in BY[t]])); w = np.full(gx.size, np.nan); w[c] = RBFInterpolator(xy[m], v[m], kernel='thin_plate_spline', smoothing=K.SMOOTH)(np.c_[gx[c], gy[c]])
        for q in BY[t]: o[q] = np.nanmean(w[z_cells[off[q]:off[q + 1]]])
    return o


if __name__ == '__main__':
    with Pool(4) as p: F = {k: v for d in p.imap_unordered(field, [H[i::40] for i in range(40)]) for k, v in d.items()}
    M = json.load(open(sys.argv[5] + '/events.json')); DI = np.load(sys.argv[4])['D']; Z = 2 ** M['zoom']; lon, lat = gx / K.KX + 140, gy / K.KY + 36
    px = (((lon + 180) / 360 * Z - M['tx0']) * 256).round().astype(int).clip(0, DI.shape[1] - 1); py = (((1 - np.log(np.tan(np.radians(lat)) + 1 / np.cos(np.radians(lat))) / np.pi) / 2 * Z - M['ty0']) * 256).round().astype(int).clip(0, DI.shape[0] - 1); di = DI[py, px]
    B = {}
    for q in Q:
        c = z_cells[off[q]:off[q + 1]]; r = R.iloc[q]; e = np.c_[gx[c], gy[c]]; i = np.argmin(np.hypot(*(e - KU).T)); s = (KU - e[i]) @ np.array([r.nx, r.ny]); B[q] = ((di[c] <= 15).mean(), s, TT['熊谷'][r.t] - F[q])
    B = pd.DataFrame(B, index=['foot', 'side', 'dT']).T; B.to_pickle(sys.argv[4].replace('dist.npz', 'line_rules.pkl'))
    def build(bad):
        q = {}
        for ty in PE.LINE:
            s = [i for i in SEL[ty] if i in B.index and not bad(B.loc[i])] if bad else SEL[ty]; E = events(ok & np.asarray(f.index.isin(R.t.iloc[s])), f.index, PE.DUR); E = E[~(np.array([miss[a:b].mean() for a, b in zip(E.start, E.end)]) > PE.MISS_MAX)].reset_index(drop=True); E = E[PE.cold_types(D, f, E, ty).ctype != 2].reset_index(drop=True)
            if ty == '南': E = E[PE.sea_wind(f, E) >= PE.SEA_SHARE].reset_index(drop=True)
            q[ty] = E
        return PE.union(q)
    ov = lambda E, G: np.array([bool(((G.start <= b) & (G.end >= a)).any()) for a, b in zip(E.start, E.end)], bool); X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); l = X.label.fillna(''); good = X[X.excluded.isna() & l.str.contains('局地前線に見える|^局地前線\\(|^CAD|暖域内の局地前線\\(|による局地前線|影響を受けた局地前線')]; TR = truth(D)
    RULE = {'今': None, '地形': lambda b: b.foot >= .5, '熊谷の側': lambda b: b.side > 0, '熊谷の気温': lambda b: b['dT'] > 0, '熊谷の気温 +1℃': lambda b: b['dT'] > 1, '熊谷の側と気温の両方': lambda b: b.side > 0 and b['dT'] > 0}
    B0 = None
    for n, g in RULE.items():
        E = build(g); B0 = E if B0 is None else B0; lost = X[X.excluded.isna().values & ~ov(X, E)]; new = E[~ov(E, B0)]; short = sum((b.end - b.start) - sum((min(b.end, e.end) - max(b.start, e.start) for e in E.itertuples() if e.start <= b.end and e.end >= b.start), pd.Timedelta(0)) > pd.Timedelta(0) for b in B0.itertuples() if ov(pd.DataFrame([b]), E)[0])
        print(f"\n{n}: 検出 {len(E)} 外した17以外 {(~ov(E, X[X.excluded.notna()])).sum()} | 消える {len(lost)} 新しい {len(new)} 短くなる {short} | 良い {hit(E, good)}/{len(good)} | " + ' '.join(f'{x} {hit(E, TR[x])}/{len(TR[x])}' for x in ('局地20', '違う10', '総観15', '日:前線', '日:違う', 'CAD85'))); print('消える:', [(int(r.event), r.ty) + ((r.label,) if isinstance(r.label, str) else ()) for r in lost.itertuples()])
    print('線の数', len(B), '地形', (B.foot >= .5).sum(), '熊谷の側', (B.side > 0).sum(), '気温', (B['dT'] > 0).sum())
