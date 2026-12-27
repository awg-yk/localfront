"""論文に日付のある事例(kanto_paper_cases.py の表)を、温度の条件を「前線をはさむ隣どうしの2地点の1組以上で X ℃以上」(案①+②、kanto_pair5_test.py の D)に置き換えたときに、どのくらい拾えるか(試し、2026-12-27、ユーザーの質問)。検出の条件は変えていない。
地点の組は2通り: 60 = 今の60地点(その時刻に観測のある地点だけ使う) / 長期 = 1990/91〜2024/25 のどの冬も観測が半分以上ある地点だけ(kanto_longterm_lines.py と同じ)
採用 = 2026-12-27 に決めた条件(今の条件の事例で、期間中に一度でも 5 ℃以上。kanto_event_select.py)
拾えた = 海からの風 + 線(50 km 以上)+ 温度の条件が6時間以上(1時間の途切れは可)続いた期間が、論文の期間と1時間以上重なる。総観規模の前線の形の除外は、2003年より前は上空の観測がないので使わない
出力: <data>/paper_pair.csv と画面。使い方: python3 kanto_paper_pair.py <hourly.pkl> <地点.csv> <data>"""
import sys, pickle
HP, SPT, D = sys.argv[1:4]; sys.argv = sys.argv[:4] + ['', 'D']
from multiprocessing import Pool
import numpy as np, pandas as pd
import kanto_grid as K, kanto_profile_runs as PR, kanto_pair5_test as Q
from kanto_profile_eval import events
from kanto_common import load_stations
C = pd.read_csv(f'{D}/paper_cases.csv'); ts = lambda s: pd.Timestamp(s.replace('時', ':00')); C['a'] = [ts(p.split('〜')[0]) for p in C.期間]; C['b'] = [ts(f"{p[:4]}-{p.split('〜')[1]}") for p in C.期間]
COND = [('今', None), ('5', 5.0), ('4', 4.0), ('3', 3.0)]

if __name__ == '__main__':
    P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); ALL = [n for n in S if n in P]; I = pd.date_range('1990-11-01', '2025-03-31 23:00', freq='h'); I = I[I.month.isin([11, 12, 1, 2, 3])]; w = np.where(I.month >= 11, I.year, I.year - 1)
    H = pd.DatetimeIndex(sorted({t for a, b in zip(C.a, C.b) for t in pd.date_range(a - pd.Timedelta('36h'), b + pd.Timedelta('36h'), freq='h')})); P = {n: P[n][~P[n].index.duplicated()] for n in ALL}
    ok = pd.DataFrame({n: (P[n].temp.reindex(I).notna() & P[n].ws.reindex(I).notna()).groupby(w).mean() for n in ALL}).min(); P = {n: P[n].reindex(H) for n in ALL}
    c = {k: P[s] for k, s in (('cho', '銚子'), ('tat', '館山'))}; X = pd.DataFrame({f'{k}_{q}': v for k, a in c.items() for q, v in (('ws', a.ws), ('u', (-a.ws * np.sin(np.radians(a.wd))).where(a.ws != 0, 0).round(2)), ('v', (-a.ws * np.cos(np.radians(a.wd))).where(a.ws != 0, 0).round(2)))}, index=H); sea = (PR.sea_wind(X, 'cho') | PR.sea_wind(X, 'tat')).values.astype(bool); Q.G13 = PR.threshold(D); out = []
    for name, N0 in (('60', ALL), ('長期', [n for n in ALL if ok[n] >= .5])):
        for i, r in C.iterrows():   # 地点の組は、その事例のころに観測のある地点だけで作る
            h = H[(H >= r.a - pd.Timedelta('36h')) & (H <= r.b + pd.Timedelta('36h'))]; N = [n for n in N0 if P[n].loc[h, ['temp', 'ws']].notna().all(axis=1).mean() > .5]; g = lambda k: np.array([P[n].loc[h, k].values for n in N]).T
            Q.T, ws, wd = g('temp').astype(float), g('ws').astype(float), np.radians(g('wd').astype(float)); Q.Vs, Q.Us = (np.where(ws == 0, 0, -ws * fn(wd)) for fn in (np.cos, np.sin)); Q.H = h; Q.xy = K.station_xy(S, N); Q.mask = K.make_mask(Q.xy); A, B = np.triu_indices(len(N), 1); k = Q.pairs(Q.xy); Q.A, Q.B = A[k], B[k]; Q.DS = np.hypot(*(Q.xy[Q.A] - Q.xy[Q.B]).T)
            with Pool(4) as p: R = pd.DataFrame(sum(p.map(Q.one, range(len(h)), chunksize=8), []), columns='t k len G dv de lat lon pairs d1 d2 d3 dm r1 rm c1'.split())
            s = sea[H.isin(h)]; m = R[(R.k == 0)].groupby('t').c1.max().reindex(h); inn = (h >= r.a) & (h <= r.b); o = dict(地点=name, 論文=r.論文, 種類=r.種類, 地点数=len(N), 時間=int(inn.sum()), 風=int(s[inn].sum()), 線=int((m.notna().values & s & inn).sum()), 差の中央値=m[inn & s].median(), 差の最大=m[inn & s].max())
            for q, v in COND:
                G = R[R.k == 1] if v is None else R[(R.k == 0) & (R.c1 >= v)]; on = s & h.isin(G.t); E = events(on, h, 6); E = E[(E.start <= r.b) & (E.end >= r.a)]; Z = events(on & inn, h, 1); o[q] = '、'.join(f'{a:%m/%d %H}〜{b:%m/%d %H}' for a, b in zip(E.start, E.end)) or '×'; o[f'{q}続'] = int(((Z.end - Z.start) / pd.Timedelta('1h') + 1).max()) if len(Z) else 0
            G = R[R.k == 1]; c = G.groupby('t').c1.max(); E = events(s & h.isin(G.t), h, 6); E = E[(E.start <= r.b) & (E.end >= r.a)]; m5 = [c[x:y].max() for x, y in zip(E.start, E.end)]; o['採用'] = '、'.join(f'{x:%m/%d %H}〜{y:%m/%d %H}(最大{v:.1f}、5℃以上{int((c[x:y] >= 5).sum())}h)' for x, y, v in zip(E.start, E.end, m5) if v >= 5) or '×'
            out.append(o)
    O = pd.DataFrame(out).round(1); O.to_csv(f'{D}/paper_pair.csv', index=False); pd.options.display.width = 330; pd.options.display.max_columns = 40
    for n, q in O.groupby('地点', sort=False):
        print(n); print(q.drop(columns='地点').to_string(index=False)); z = q[q.種類 != '局地前線なし']; print({c: f"{(z[c] != '×').sum()}/{len(z)}" for c in [*(c for c, _ in COND), '採用']})
