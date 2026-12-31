"""論文に日付のある事例(paper_cases.csv)を、今の条件①〜③でどのくらい拾えるか(答え合わせ、2026-12-31、ユーザーの質問)。1990年代も同じ計算をする。
地点は、その事例のころに気温と風の観測がある地点だけ。前後36時間を計算し、3つの条件を満たす線のつながり(kanto_profile_runs.py の choose)が6時間以上(1時間の途切れは可)続いた期間が、論文の期間と1時間以上重なれば「拾えた」。④(総観規模の前線を除く)は使わない。
出力: <data>/paper_now.csv と画面。使い方: python3 kanto_paper_now.py <hourly.pkl> <地点.csv> <data>"""
import sys, pickle
HP, SPT, D = sys.argv[1:4]
from multiprocessing import Pool
import numpy as np, pandas as pd
import kanto_grid as K, kanto_profile_runs as PR, kanto_front_line as FL
from kanto_profile_eval import events
from kanto_common import load_stations
C = pd.read_csv(f'{D}/paper_cases.csv'); ts = lambda s: pd.Timestamp(s.replace('時', ':00')); C['a'] = [ts(p.split('〜')[0]) for p in C.期間]; C['b'] = [ts(f"{p[:4]}-{p.split('〜')[1]}") for p in C.期間]

if __name__ == '__main__':
    P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); ALL = [n for n in S if n in P]; h36 = pd.Timedelta('36h'); W = [pd.date_range(a - h36, b + h36, freq='h') for a, b in zip(C.a, C.b)]; J = pd.DatetimeIndex(sorted({t for h in W for t in h})); P = {n: P[n][~P[n].index.duplicated()].reindex(J) for n in ALL}; out = []
    uv = lambda x: ((-x.ws * np.sin(np.radians(x.wd))).where(x.ws != 0, 0), (-x.ws * np.cos(np.radians(x.wd))).where(x.ws != 0, 0))
    X = pd.DataFrame({f'{k}_{q}': v for k, s in (('cho', '銚子'), ('tat', '館山')) for q, v in zip(('ws', 'u', 'v'), (P[s].ws, *(z.round(2) for z in uv(P[s]))))}); sea = (PR.sea_wind(X, 'cho') | PR.sea_wind(X, 'tat')).astype(bool)
    for r, h in zip(C.itertuples(), W):
        N = [n for n in ALL if P[n].loc[h, ['temp', 'ws']].notna().all(axis=1).mean() > .5]; g = lambda k: np.array([P[n].loc[h, k].values for n in N], float).T
        PR.T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); PR.Vs, PR.Us = (np.where(ws == 0, 0, -ws * fn(wd)) for fn in (np.cos, np.sin)); PR.xy = K.station_xy(S, N); PR.mask = K.make_mask(PR.xy); A, B = np.triu_indices(len(N), 1); k = PR.SL.neighbours(PR.xy); PR.A, PR.B = A[k], B[k]; PR.DS = np.hypot(*(PR.xy[PR.A] - PR.xy[PR.B]).T)
        s = sea[h].values
        with Pool(4) as p: Q = p.map(PR.one, range(len(h)), chunksize=4); Z = PR.choose(Q, s, p)
        c = pd.Series({h[i]: z[1] for i, z in Z.items() if z[2] == 1}, dtype=float).reindex(h).fillna(0); E = [e for n in c[c > 0].unique() for e in [events((c == n).values, h, 6)] if len(e)]; E = pd.concat(E).sort_values('start') if E else pd.DataFrame(columns=['start', 'end']); E = E[(E.start <= r.b) & (E.end >= r.a)]; i = (h >= r.a) & (h <= r.b)
        out.append(dict(論文=r.論文, 種類=r.種類, 期間=r.期間, 地点数=len(N), 拾えた期間='、'.join(f'{a:%m/%d %H}〜{b:%m/%d %H}時' for a, b in zip(E.start, E.end)) or '×', 時間=int(i.sum()), 風=int(s[i].sum()), 線と気温差=int(sum(len(Q[j]) > 0 for j in np.flatnonzero(i))), すべて=int((c[i] > 0).sum())))
    O = pd.DataFrame(out); O.to_csv(f'{D}/paper_now.csv', index=False); pd.options.display.width = 260; print(O.to_string()); z = O[O.種類 != '局地前線なし']; print((z.拾えた期間 != '×').sum(), '/', len(z))
