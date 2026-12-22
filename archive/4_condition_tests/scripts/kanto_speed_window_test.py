"""試し(2026-12-22): スタート地点の格子で速度を数えるとき、時間の幅を1・2・3時間のどれにするか。
使い方: 2_kanto_front/scripts/ で PYTHONPATH=. python3 ../../archive/4_condition_tests/scripts/kanto_speed_window_test.py <hourly.pkl> <点ごとの速度の出力.pkl>
【見るもの】 停滞の割合・地域の速さ / 続く区間で向きが逆になる割合(ぶれ) / 冬を半分ずつに分けた地図どうしの相関(再現性、50通りの中央値)
"""
import sys, os
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.spatial import cKDTree
import kanto_speed_map as M, kanto_speed as KS, kanto_grid as K
from kanto_speed_cells import REG
SP = '../data/kanto_amedas_stations_alt200.csv'; D = '../data'; DM = {1: 40., 2: 50., 3: 60.}
def one(a):
    e, s, f = a; H = pd.date_range(s, f, freq='h'); st = [KS.hour_state(t) for t in H]; out = []
    for w, dm in DM.items():
        for i in range(len(H) - w):
            A, B = st[i], st[i + w]
            if not (A and B): continue
            ok = np.isfinite(A['n']).all(1)
            if ok.sum() < KS.NMIN: continue
            d, j = cKDTree(B['P']).query(A['P'][ok], distance_upper_bound=dm); m = np.isfinite(d)
            if m.sum() < KS.NMIN: continue
            pa = A['P'][ok][m]; v = -((B['P'][j[m]] - pa) * A['n'][ok][m]).sum(1) / w
            out.append(pd.DataFrame(dict(w=w, event=e, t=H[i], x=pa[:, 0], y=pa[:, 1], v=v)))
    return pd.concat(out) if out else None
if __name__ == '__main__':
    HP, OUT = sys.argv[1:3]; sp = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end'])
    if not os.path.exists(OUT):
        with Pool(None, initializer=M.init, initargs=(HP, SP, D)) as p: P = pd.concat([r for r in p.imap_unordered(one, [(int(r.event), r.start, r.end) for r in sp.itertuples()], chunksize=4) if r is not None])
        P.to_pickle(OUT)
    P = pd.read_pickle(OUT); P['lon'] = (np.round((P.x / K.KX + 140) / .05) * .05).round(2); P['lat'] = (np.round((P.y / K.KY + 36) / .05) * .05).round(2)
    win = sp.set_index('event').start.apply(lambda t: t.year + (t.month >= 7)); ys = np.sort(win.unique()); rng = np.random.default_rng(20261222); half = [rng.permutation(ys)[:8] for _ in range(50)]
    s = P.groupby(['w', 'lat', 'lon', 'event', 't']).v.median().reset_index(); c = s.groupby(['w', 'lat', 'lon', 'event']).v.agg(v='median', n='size').reset_index()
    c['type'] = np.where(c.v >= 2, 'adv', np.where(c.v <= -2, 'ret', 'stall')); c['win'] = c.event.map(win); MP = {}
    T = pd.read_csv(f'{D}/stall_terrain_cells.csv')[['clat', 'clon', 'coast_km']]; c = c.merge(T, left_on=['lat', 'lon'], right_on=['clat', 'clon'], how='left')
    for w, g in c.groupby('w'):
        print(f'== {w}時間', len(g), (g.type.value_counts(normalize=True) * 100).round(0).to_dict(), '分類した格子×事例あたりの時刻数', round(g.n.mean(), 2))
        l = P[P.w == w].groupby(['event', 't']).v.median().reset_index(); q = l.merge(l.assign(t=l.t - pd.Timedelta(hours=w)), on=['event', 't'], suffixes=('', '2'))
        print('  線全体: |v| 中央値', round(l.v.abs().median(), 2), ' 続く区間の相関', round(q.v.corr(q.v2), 2), ' 両方2 km/h以上のとき逆向き', round(((q.v * q.v2 < 0)[(q.v.abs() >= 2) & (q.v2.abs() >= 2)]).mean() * 100), '%')
        for nm in ('関東全体', '東京湾の北岸〜千葉県北西部', '東京・神奈川', '千葉県東部・九十九里', '36.0°N以北'):
            z = g[REG[nm](g)]; print('  ', nm, [round(z[z.type == t].groupby('event').v.median().abs().median(), 1) for t in ('adv', 'ret')], '停滞%', round((z.type == 'stall').mean() * 100))
        print('   海岸距離別の停滞%', [round((g[(g.coast_km >= a) & (g.coast_km < b)].type == 'stall').mean() * 100) for a, b in ((0, 5), (5, 10), (10, 20), (20, 30), (30, 50), (50, 999))])
        for t in ('adv', 'stall', 'ret'):
            R = []; z = g[g.type == t]; f = (lambda x: x.groupby(['lat', 'lon']).size()) if t == 'stall' else (lambda x: x.groupby(['lat', 'lon']).v.agg(lambda q: np.median(np.abs(q)) if len(q) >= 5 else np.nan).dropna())
            for h in half[:50 if t == 'stall' else 15]:
                m = z.win.isin(h); a, b = f(z[m]).align(f(z[~m]), join='outer' if t == 'stall' else 'inner', fill_value=0 if t == 'stall' else None); R.append(a.corr(b))
            MP[w, t] = f(z); print(f'   {t}: 冬の半分どうしの相関 {np.median(R):.2f}', '格子', len(MP[w, t]), end='')
        print()
    for w in (1, 2): print(w, '時間と3時間の地図の相関', {t: round((lambda ab: ab[0].corr(ab[1]))(MP[w, t].align(MP[3, t], join='outer' if t == 'stall' else 'inner', fill_value=0 if t == 'stall' else None)), 2) for t in ('adv', 'stall', 'ret')})
