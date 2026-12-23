"""試し(2026-12-23、ユーザーの質問): 「地上に海からの風がない(南風成分も東風成分も < 1 m/s)」を、熊谷でなく前橋で見たら事例がどう変わるか。
ほかの条件(線、上空、海岸の風、冷気層の型、抜け)は今のまま。profile_runs.csv.gz は熊谷の南風が 2 m/s 以上の時刻の線を持たないので、その時刻の線をここで引き足す。
使い方(2_kanto_front/scripts で): PYTHONPATH=. python3 ../../archive/4_condition_tests/scripts/kanto_maebashi_surface_test.py <hourly.pkl> <stations.csv> <data> <一時出力フォルダ>"""
import sys, pickle, os, shutil
from multiprocessing import Pool
import numpy as np, pandas as pd
import kanto_grid as K, kanto_front_line as FL, kanto_profile_events as PE
from kanto_common import load_stations
from kanto_profile_runs import flags, threshold
from kanto_profile_eval import truth, hit, events
HP, SPT, D, W = sys.argv[1:5]
f = flags(D); A = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in A]; xy = K.station_xy(S, N); mask = K.make_mask(xy); THR = [threshold(D, 20)]
H = f.index[((f.kum >= 0) | f.kum.isna()) & (f.sfc >= 2)]
g = lambda k, h=H: np.array([A[n][k][~A[n].index.duplicated()].reindex(h).values for n in N]).T
T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); Vs, Us = np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd))
m = A['前橋']; m = m[~m.index.duplicated()].reindex(f.index); mv, mu = (pd.Series(np.where(m.ws == 0, 0, -m.ws * c(np.radians(m.wd))), f.index) for c in (np.cos, np.sin))


def one(i):
    F, V, U = (K.interp(xy, z, mask) for z in (T[i], Vs[i], Us[i]))
    return [(H[i], 20, r['ty'], r['len'], r['G'], r['dv'], r['de'], r['lat'], r['lon'], r['nx'], r['ny'], FL.cells(r['xy'])) for r in FL.lines(F, V, U, THR, 30, check=False)]


if __name__ == '__main__':
    with Pool(4) as p: X = [x for r in p.imap(one, range(len(H)), chunksize=32) for x in r]
    R = pd.read_csv(f'{D}/profile_runs.csv.gz', parse_dates=['t']); z = np.load(f'{D}/profile_runs_cells.npz'); print('引き足した時刻', len(H), '線', len(X))
    os.makedirs(W, exist_ok=True); pd.concat([R, pd.DataFrame([x[:11] for x in X], columns=R.columns).round(3)]).to_csv(f'{W}/profile_runs.csv.gz', index=False)
    np.savez_compressed(f'{W}/profile_runs_cells.npz', n=np.r_[z['n'], [len(x[11]) for x in X]], cells=np.r_[z['cells'], np.concatenate([x[11] for x in X]).astype(np.int32)])
    miss = PE.missing(D); out = (f.index >= PE.GAP[0]) & (f.index <= PE.GAP[1]); r = pd.read_csv(f'{W}/profile_runs.csv.gz', parse_dates=['t']); L = {ty: r.iloc[PE.front_lines(W, ty)[3]] for ty in PE.LINE}
    kum = ~(f.sfc >= 1) & ~(f.sfcu <= -1); mae = ~(mv >= 1) & ~(mu <= -1); none = pd.Series(True, f.index)

    def build(sf):
        q = {}; on_all = pd.Series(False, f.index)
        for ty in PE.LINE:
            ge = lambda s, a: (s >= a) | s.isna(); ok = ge(f.kum, 1) & sf
            if ty == '南': ok &= ge(f.katm, 2)
            on = ok.values & np.asarray(f.index.isin(L[ty].t)) & ~out; on_all |= on; E = events(on, f.index, PE.DUR); E = E[~(np.array([miss[a:b].mean() for a, b in zip(E.start, E.end)]) > PE.MISS_MAX)].reset_index(drop=True); E = E[PE.cold_types(W, f, E, ty).ctype != 2].reset_index(drop=True)
            if ty == '南': E = E[PE.sea_wind(f, E) >= PE.SEA_SHARE].reset_index(drop=True)
            q[ty] = E
        return PE.union(q), on_all
    TR = truth(D); J = pd.read_csv(f'{D}/events_judged_new.csv').merge(pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end'])[['event', 'start', 'end', 'excluded']], on='event')
    s = J.label; good = J[s.str.contains('局地前線に見える|^局地前線\\(|^CAD|暖域内の局地前線\\(|による局地前線|影響を受けた局地前線')]; bad = J[s.str.contains('局地前線ではない|難しい|^総観規模の前線(?!の影響)')]
    B, onB = build(kum); O = {'熊谷(今)': (B, onB), '前橋': build(mae), 'どちらか': build(kum | mae), '両方': build(kum & mae), '問わない': build(none)}
    ov = lambda E, Q: np.array([bool(((Q.start <= b) & (Q.end >= a)).any()) for a, b in zip(E.start, E.end)], bool)
    for k, (E, on) in O.items():
        h = ((E.end - E.start) / pd.Timedelta('1h') + 1); print(f"\n{k}: {len(E)}事例 {E.ty.value_counts().to_dict()} 時間の中央値 {h.median():.0f} 満たす時刻 {on.sum()} | 今と重なる {ov(E, B).sum()} 新しい {(~ov(E, B)).sum()} 今から消える {(~ov(B, E)).sum()} | 目で見た 良い {hit(E, good)}/{len(good)} 違う・総観 {hit(E, bad)}/{len(bad)} | 以前の判定 " + ' '.join(f'{n} {hit(E, TR[n])}/{len(TR[n])}' for n in ('局地20', '違う10', '総観15', '日:前線', '日:違う', 'CADよい5', 'CAD85')))
    M, onM = O['前橋']; pd.set_option('display.width', 250)
    # 熊谷の条件で落ちて、前橋なら残る時刻に、線が熊谷の北にあるか
    q = pd.concat(L.values()); d = onM & ~onB; e = onB & ~onM; near = q[(q.lon - 139.38).abs() < 9]; kn = lambda t: q[q.t.isin(t)].groupby('t').lat.max(); print('\n前橋なら加わる時刻', d.sum(), ' 熊谷だけの時刻', e.sum(), ' 線の緯度(中央値) 加わる', kn(f.index[d]).median().round(2), ' 熊谷だけ', kn(f.index[e]).median().round(2), ' 共通', kn(f.index[onB & onM]).median().round(2))
    print('加わる時刻の熊谷の風', '南風成分>=1', (f.sfc[d] >= 1).mean().round(2), '東風成分>=1', (f.sfcu[d] <= -1).mean().round(2), ' 加わる時刻の時別', np.bincount(f.index[d].hour, minlength=24).tolist())
    print('熊谷だけの時刻の前橋の風', '南風成分>=1', (mv[e] >= 1).mean().round(2), '東風成分>=1', (mu[e] <= -1).mean().round(2), ' 時別', np.bincount(f.index[e].hour, minlength=24).tolist())
    n = M[~ov(M, B)].copy(); c = q.sort_values('len').groupby('t')[['lat', 'lon', 'G']].last(); n['h'] = ((n.end - n.start) / pd.Timedelta('1h') + 1).astype(int)
    for k in c: n[k] = [round(c[k][a:b].median(), 2) for a, b in zip(n.start, n.end)]
    n['熊谷海風'] = [round(1 - kum[a:b].mean(), 2) for a, b in zip(n.start, n.end)]; n.to_csv(f'{W}/maebashi_new.csv', index=False); print('\n新しい事例\n', n.to_string()); x = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); lo = x[~ov(x, M)]; print('\n消える事例\n', lo[['event', 'start', 'hours', 'ty', 'lat', 'lon', 'label', 'excluded']].to_string())

    # 熊谷が前線の暖かい側に入っているか: 熊谷に一番近い線(80 km 以内)の、熊谷に一番近い格子から見て、熊谷が暖かい側(線の nx・ny の向き)にあるか
    r2, off, cell, sel = PE.front_lines(W)[0], *PE.front_lines(W)[1:]; ny_, nx_ = K.LAT.size, K.LON.size; la0, lo0 = S['熊谷'][:2]; row = {}
    for i in sel:
        c = cell[off[i]:off[i + 1]]; dy, dx = (la0 - K.LAT[c // nx_]) * 111.2, (lo0 - K.LON[c % nx_]) * 111.2 * np.cos(np.radians(36)); j = np.hypot(dx, dy).argmin(); u = r.iloc[i]; t = u.t; v = (np.hypot(dx, dy)[j], dx[j] * u.nx + dy[j] * u.ny)
        if t not in row or v[0] < row[t][0]: row[t] = v
    w = pd.DataFrame(row, index=['dist', 'side']).T.reindex(f.index); warm = (w.dist <= 80) & (w.side > 0)
    for k, a in (('今の条件の時刻', onB), ('前橋なら加わる時刻', d), ('熊谷だけの時刻', e)): print(k, a.sum(), '熊谷が暖かい側', warm[a].sum(), f'({warm[a].mean():.0%})')
    n['熊谷暖側'] = [round(warm[a:b].mean(), 2) for a, b in zip(n.start, n.end)]; NS = pd.read_csv(sys.argv[5], parse_dates=['start', 'end']); n['北の11事例'] = ov(n, NS)
    n['西の山沿い'] = (n.ty == '東') & (n.lon < 139.6); print('新しい', len(n), ' 熊谷が暖かい側の時刻が半分以上', (n['熊谷暖側'] >= .5).sum(), ' 1時刻でも', (n['熊谷暖側'] > 0).sum(), ' 東の型で139.6°Eより西', n['西の山沿い'].sum(), ' 前に見た北の11事例と重なる', n['北の11事例'].sum(), '/', ov(NS, M).sum(), ' 開始17〜23時', n.start.dt.hour.between(17, 23).sum()); print(pd.crosstab(n['西の山沿い'], n['熊谷暖側'] >= .5)); print(n[n['熊谷暖側'] > 0].to_string())
    lo = lo.copy(); lo['前橋南'] = [round((mv[a:b] >= 1).mean(), 2) for a, b in zip(lo.start, lo.end)]; lo['前橋東'] = [round((mu[a:b] <= -1).mean(), 2) for a, b in zip(lo.start, lo.end)]; print(lo[['event', '前橋南', '前橋東', 'label']].to_string())
    b5 = pd.read_csv(f'{D}/events_226_judged.csv'); print('前橋の風速の中央値: 熊谷の条件の時刻', m.ws[onB].median(), '熊谷', A['熊谷'].ws[~A['熊谷'].index.duplicated()].reindex(f.index)[onB].median())
