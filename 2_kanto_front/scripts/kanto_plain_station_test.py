"""内陸の標高の高い地点(冷気がたまりやすい盆地・谷・台地)を条件②に使わない案と、必要な組の数(2組・3組)の比較(2027-01-01、ユーザー「No.1・2 は赤い線が前線と関係ない山と平野の所にある。CAD をうまく拾えていない」)。組の決め方は今と同じ(kanto_pair_count.py)で、標高 h m 以上の地点を除いてから隣どうしの網を作り直す
使い方: python3 kanto_plain_station_test.py <hourly.pkl> <地点.csv> <data> <前の一覧(294事例)の data> <294事例の events.json> <候補の線 C.pkl>"""
import sys, json, pickle
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_profile_runs as PR, kanto_profile_events as PE, kanto_pair_count as PC
from kanto_common import load_stations
from kanto_profile_eval import hit, events
HP, SPT, D, D0, EJ, CP = sys.argv[1:7]; P = pickle.load(open(HP, 'rb')); St = load_stations(SPT); ALL = [n for n in St if n in P]; P = {n: P[n][~P[n].index.duplicated()] for n in ALL}; q = pd.read_csv(SPT).set_index('地点名')['標高(m)']; ALT = {n: float(q[n.split('（')[0]]) for n in ALL}
f = PR.flags(D); I = f.index; sea = (f.sea_cho | f.sea_tat).values.astype(bool); ix = pd.Series(np.arange(len(I)), I); syn = lambda a, b: (f.dep[a:b].dropna() >= PE.COLD_H).mean() >= PE.COLD_SHARE and f.turn[a:b].mean() <= -PE.TURN
def count(N, t):
    X = np.asarray(K.station_xy(St, N), float); A, B = PC.pairs(X); T, ws, wd = (np.array([P[n][k].reindex(t).values for n in N], float).T for k in ('temp', 'ws', 'wd')); wd = np.radians(wd); _, _, m, h, c = PC.counted(T, np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd)), X, A, B); return X, A, B, m, h, c
def detect(n, k):
    on = sea & (n >= k); E = events(on, I, 6); return on, E[[not syn(a, b) for a, b in zip(E.start, E.end)]].reset_index(drop=True)
ov = lambda E, a, b: bool(((E.start <= b) & (E.end >= a)).any()); R = lambda p: (lambda x: x[x.excluded.isna()])(pd.read_csv(f'{p}/event_exclusions.csv', parse_dates=['start', 'end'])); J0, J1 = R(D0), R(D); C = J0[J0.label.notna()]; O = [e for e in json.load(open(EJ))['events'] if e['cls'] in ('stationary', 'middle', 'moving', 'none')]; fr = lambda t: pd.DataFrame([(pd.Timestamp(e['start']), pd.Timestamp(e['end']), e['id']) for e in O if e['ft'] == t], columns=['start', 'end', 'id'])


if __name__ == '__main__':
    LN = pickle.load(open(CP, 'rb')); ts = lambda s: pd.Timestamp(s.replace('時', ':00')); Q = pd.read_csv(f'{D}/paper_cases.csv'); uv = lambda x: ((-x.ws * np.sin(np.radians(x.wd))).where(x.ws != 0, 0), (-x.ws * np.cos(np.radians(x.wd))).where(x.ws != 0, 0)); PP = []; o = []
    for r in Q.itertuples():
        a, b = ts(r.期間.split('〜')[0]), ts(f"{r.期間[:4]}-{r.期間.split('〜')[1]}"); h = pd.date_range(a - pd.Timedelta('36h'), b + pd.Timedelta('36h'), freq='h'); Y = pd.DataFrame({f'{k}_{q}': v for k, s in (('cho', '銚子'), ('tat', '館山')) for y in [P[s].reindex(h)] for q, v in zip(('ws', 'u', 'v'), (y.ws, *(z.round(2) for z in uv(y))))}); PP.append((r.種類, a, b, h, (PR.sea_wind(Y, 'cho') | PR.sea_wind(Y, 'tat')).values.astype(bool), [n for n in ALL if P[n][['temp', 'ws']].reindex(h).notna().all(axis=1).mean() > .5]))
    for z in (200, 110, 90, 80, 70, 60):
        N = [n for n in ALL if ALT[n] < z]; X, A, B, m, h, c = count(N, I); n = m.sum(1); mid = (X[A] + X[B]) / 2; pn = [count([x for x in g if ALT[x] < z], t)[3].sum(1) for _, _, _, t, _, g in PP]
        for k in (3, 2):
            on, E = detect(n, k); far = []; cho = []; ln = []
            for a, b in zip(E.start, E.end):
                u = v = 0; w = []
                for i in range(ix[a], ix[b] + 1):
                    if not on[i]: continue
                    w.append({N[x] for x in h[i][m[i]]} == {'銚子'}); ln.append(max((l['len'] for l in LN[i]), default=0) >= 50)
                    if LN[i]: d = cKDTree(max(LN[i], key=lambda l: l['w'])['q']).query(mid[m[i]])[0] > 20; u += d.sum(); v += len(d)
                far.append(u / v if v else 1); cho.append(np.mean(w))
            pa = [(t != '局地前線なし', ov(events(s & (y >= k), hh, 6), a, b)) for (t, a, b, hh, s, _), y in zip(PP, pn)]
            o.append(dict(標高=z, 地点=len(N), 組=k, 事例=len(E), No1=ov(E, *J1[J1.event == 1][['start', 'end']].values[0]), No2=ov(E, *J1[J1.event == 2][['start', 'end']].values[0]), No3_10=hit(E, J1[J1.event.between(3, 10)]), 今190=hit(E, J1), 確認57=hit(E, C), 熱110=hit(E, fr(0)), 房総77=hit(E, fr(1)), CAD30=hit(E, fr(2)), 東風66=hit(E, fr(3)), 論文15=sum(y for x, y in pa if x), 前線なし=sum(y for x, y in pa if not x), 離れた=int((np.array(far) >= .5).sum()), 銚子だけ=int((np.array(cho) >= .5).sum()), 線50km=round(np.mean(ln), 3)))
            if (z, k) == (80, 2):
                no = lambda G, c: [int(x) for x, a, b in zip(G[c], G.start, G.end) if not ov(E, a, b)]; new = E[[not ov(J1, a, b) for a, b in zip(E.start, E.end)]]; print('除く地点', {x: int(v) for x, v in ALT.items() if v >= z}); print('今の190から外れる', no(J1, 'event'), '確認済み', no(J1[J1.label.notna()], 'event')); print('新しい', len(new), 'うち294にある', sum(ov(J0, a, b) for a, b in zip(new.start, new.end))); print('294の CAD で入らない', no(fr(2), 'id')); g = fr(2); print('CAD で新しく入る', [int(i) for i, a, b in zip(g.id, g.start, g.end) if ov(E, a, b) and not ov(J1, a, b)]); print('確認57で入らない', no(C, 'event'))
    pd.options.display.width = 250; pd.options.display.max_columns = 30; print(pd.DataFrame(o).to_string())
