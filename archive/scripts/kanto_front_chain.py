"""境界ペアがつながって1本のライン(鎖)になっているかを調べる(試作)。

  - 各時刻の境界ペアの中点を、距離 LINK_KM(40 km)以内でつなぎ、つながったものを1つの「鎖」とする。
  - 鎖の長さ = 鎖に含まれる中点の、最も離れた2点の距離(km)。鎖の組数 = 含まれる境界ペアの数。
  - 事例ごとに、事例の前後3時間で、各時刻の「最長の鎖の長さ」の最大値と、鎖の長さが CHAIN_MIN(80 km)以上の時間数を出す。
  - 前線がラインとして連続しているなら長い鎖ができ、散らばっていれば短い鎖が複数できる。
使い方: python3 kanto_front_chain.py <hourly.pkl> <stations.csv> <events csvのフォルダ> <出力csv>
"""
import sys, glob, math
import numpy as np, pandas as pd
from kanto_front_hourly import load_stations
import kanto_front_hourly as H

LINK_KM = 40.0; CHAIN_MIN = 80.0
KX = 111.2 * math.cos(math.radians(36)); KY = 111.2


def chains(mids, link=LINK_KM):
    n = len(mids); par = list(range(n))
    def f(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for a in range(n):
        for b in range(a + 1, n):
            if math.hypot(mids[a][0] - mids[b][0], mids[a][1] - mids[b][1]) <= link: par[f(a)] = f(b)
    comp = {}
    for i in range(n): comp.setdefault(f(i), []).append(i)
    out = []
    for ids in comp.values():
        P = np.array([mids[i] for i in ids])
        L = max((math.hypot(*(P[a] - P[b])) for a in range(len(P)) for b in range(a, len(P))), default=0.0)
        out.append((L, len(ids)))
    return sorted(out, reverse=True)


if __name__ == '__main__':
    import pickle
    A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2])
    A = {k: v.loc['2023-11-28':'2024-03-02'] for k, v in A.items()}
    q = dict(H.P); q['DT'] = 3.0
    E, pairs = H.edges_by_hour(A, S, q)
    mid = [((S[i][1] + S[j][1]) / 2 * KX, (S[i][0] + S[j][0]) / 2 * KY) for i, j in pairs]
    ev = pd.concat([pd.read_csv(f, parse_dates=['t_start', 't_end']) for f in sorted(glob.glob(f'{sys.argv[3]}/front_stn_events_*.csv'))]); ev = ev[ev.cand]
    rows = []
    for r in ev.itertuples():
        a = r.t_start - pd.Timedelta('3h'); b = r.t_end + pd.Timedelta('3h')
        Ls = []; Ns = []
        for t in pd.date_range(a, b, freq='h'):
            if t not in E.index: continue
            ids = np.where(E.loc[t].values)[0]
            if len(ids) < 3: continue
            c = chains([mid[k] for k in ids])
            Ls.append(c[0][0]); Ns.append(c[0][1])
        rows.append(dict(event=f'{r.t_start:%m/%d %H}', kind=r.kind, hours=len(Ls), max_chain_km=max(Ls) if Ls else np.nan,
                         median_chain_km=float(np.median(Ls)) if Ls else np.nan, hours_chain_ge80=int(sum(1 for x in Ls if x >= CHAIN_MIN))))
    R = pd.DataFrame(rows); R.round(0).to_csv(sys.argv[4], index=False)
    pd.options.display.width = 200; print(R.round(0).to_string(index=False))
