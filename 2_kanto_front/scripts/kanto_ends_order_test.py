"""試し(2026-12-30、ユーザーの質問「No.1 の21時・22時に、千葉県北部の F ≥ 1 の領域に線が引かれないのはなぜか」から)。採用していない。
「両端を温度傾度で延ばす」案(make_viewer_ends.py)は、延ばす前の線で 50 km 以上・5 ℃以上の組 を判定するので、延ばせば満たす線も落ちる。先に延ばしてから判定すると、線と事例がどう変わるか。
  観測値 先に延ばす / ならした気温 先に延ばす = 比べる気温が、ならす前(観測地点では観測値)か、10 kmでならした気温か。延ばす前の線は 20 km 以上
使い方: python3 kanto_ends_order_test.py <hourly.pkl> <地点.csv> <data> <出力.pkl>"""
import sys, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd
import kanto_front_line as FL, kanto_strong_lines as SL, kanto_profile_runs as PR, kanto_gradient_line_test as GL, kanto_region_line_test as RT, kanto_region_mean_test as RM, kanto_weighted_line_test as WL, kanto_edge_cut_line_test as EC, kanto_follow_pairs_line_test as FP
L0 = 20


def best(i, m):
    """線がまたぐ組の (暖気側 − 寒気側) の最大(10 km より近い組は ℃/10 km)"""
    T = RT.C['T'][i]; s = SL.sides(RT.C['xy'], RT.A, RT.B, m); v = (T[RT.A] - T[RT.B]) * s / np.minimum(RT.DS, 10) * 10; v = v[(s != 0) & np.isfinite(v)]; return float(v.max().round(3)) if len(v) else -9.


def one(i, only=None):
    if np.isfinite(RT.C['T'][i]).sum() < 20 or np.isfinite(RT.C['V'][i]).sum() < 20: return [], []
    F, p, W = RM.fields(i)
    if not (W > 0).any() or np.isnan(p['T']).all(): return [], []
    D = WL.center(p['T'], W, (20,)); fm, X = FP.on_pairs(p['h']); FP.GRAD = True; R = []
    for Z in (D - p['T'] + F[0], D)[:only]:
        o = []
        for m in FL.trace(p, Z, 0, L0, '南東', True):
            q = EC.line(m['xy']); r = FP.hybrid(q, RT.C['T'][i], fm, X, p['h'], lambda k: fm[k] >= FL.FMIN, True, False)[0]; r = FP.fin(q if r is None else r)
            if r is None or best(i, dict(xy=r, wn=FL.normal(r, m['xy'], m['wn']))) < SL.T_MIN: continue
            f = np.nan_to_num(p['h'](r[:, ::-1]), nan=0); o.append(dict(w=float(np.maximum(f, 0).mean() * FL.length(r)), q=r))
        R.append(o)
    return R


if __name__ == '__main__':
    HP, SPT, D, OUT = sys.argv[1:5]; f = PR.flags(D); H = f.index; on = (f.sea_cho | f.sea_tat).values; G = GL.setup(HP, SPT, H); RT.C = dict(xy=G['xy'], mask=G['mask'], **{k: G[k].astype(float) for k in 'TVU'}); RT.A, RT.B, RT.DS, RT.H = G['A'], G['B'], G['DS'], H; FP.setup(); I = np.flatnonzero(on); X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); kp = X[X.excluded.isna()]; cf = kp[kp.label.notna()]; res = {}
    with Pool(4) as pool:
        R = pool.map(one, I, chunksize=24)
        for n, nm in enumerate(('観測値 先に延ばす', 'ならした気温 先に延ばす')):
            C = [[] for _ in H]
            for i, r in zip(I, R): C[i] = r[n]
            S = PR.choose(C, on, pool); z = pd.DataFrame([(v[1], i) for i, v in S.items() if v[2] == 1], columns=['ch', 'i']).groupby('ch').i.agg(['min', 'max']); E = [(H[a], H[b]) for a, b in z[z['max'] - z['min'] >= 5].values]; ov = lambda q: [any(x <= b and y >= a for x, y in E) for a, b in zip(q.start, q.end)]; res[nm] = (C, S, E)
            inh = np.zeros(len(H), bool)
            for a, b in zip(kp.start, kp.end): inh |= (H >= a) & (H <= b)
            print(nm, ' 事例', len(E), ' 268のうち', sum(ov(kp)), ' 確認済み55のうち', sum(ov(cf)), [int(e) for e, v in zip(cf.event, ov(cf)) if not v], ' 新しい', sum(not ((X.start <= b) & (X.end >= a)).any() for a, b in E), ' 今の事例の時刻で候補なし%', round(100 * np.mean([len(C[i]) == 0 for i in np.flatnonzero(inh & on)]), 1))
            for t in pd.date_range('2009-11-04 19:00', '2009-11-05 01:00', freq='h'):
                i = H.get_loc(t); s = S.get(i); print('  ', t.hour, [f"{'*' if s and s[0] == k else ''}F{c['w']:.0f} {FL.length(c['q']):.0f}km 東{c['q'][:, 0].min():.0f}〜{c['q'][:, 0].max():.0f} 北{c['q'][:, 1].min():.0f}〜{c['q'][:, 1].max():.0f}" for k, c in enumerate(C[i])], s and s[1:])
    pickle.dump(res, open(OUT, 'wb'))
