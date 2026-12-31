"""藤部 (1992) の条件に当てはまる候補(kanto_fujibe.py。同じ向きの通過が8地点以上。(h) の目視と「移動する線として追える」の確認はしていない)で、今の線の引き方(条件③、kanto_front_line.py)で不連続線を引けるか(2026-12-31、ユーザーの質問)。
毎時の線は、選んだ線(profile_runs.csv.gz)があればそれ、なければその時刻だけで温度傾度の合計が一番大きい候補(①海からの風・②気温差は使わない。ビューアと同じ)。
型は、通過の直後の風(通過した地点のベクトル平均)で論文と同じように分ける。暖気の前線: WsE 90〜180°、Wsw 180〜240°、WNw 270〜360°。寒気の前線は同じ角度ではなく8方位で見る。
位置の一致: 通過は t−1 時から t 時の間に起きるので、地点からその2時刻の線までの近いほうの距離が20 km以内なら「合う」。目安として、同じ時刻の線と、藤部の全地点(通過しなかった地点も)との割合も出す。
出力: <data>/fujibe_line_check.csv と画面。使い方: python3 kanto_fujibe_line_check.py <hourly.pkl> <地点.csv> <data>"""
import sys, pickle
HP, SPT, D = sys.argv[1:4]
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_front_line as FL
from kanto_common import load_stations
NEAR = 20; h1 = pd.Timedelta('1h')


def one(t):
    r = [K.interp(xy, z, mask) for z in Z[t]]; L = FL.lines(*r, pick=PK.get(t))
    return t, (L[0]['xy'], L[0]['len'], L[0]['ty']) if L else None


if __name__ == '__main__':
    P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = K.station_xy(S, N); mask = K.make_mask(xy); PK = FL.picks(D); at = dict(zip(N, xy)); R = pd.read_csv(f'{D}/profile_runs.csv.gz', parse_dates=['t']); ALL3 = set(R[R.core == 1].t)
    C = pd.read_csv(f'{D}/fujibe_candidates.csv', parse_dates=['start', 'end']); Q = pd.read_csv(f'{D}/fujibe_passages.csv', parse_dates=['t']); E = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); E = E[E.excluded.isna()]
    H = pd.DatetimeIndex(sorted({t for a, b in zip(C.start, C.end) for t in pd.date_range(a - h1, b, freq='h')})); P = {n: P[n][~P[n].index.duplicated()].reindex(H) for n in set(N) | set(Q.station)}; g = lambda k: np.array([P[n][k].values for n in N], float).T; T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); V, U = (np.where(ws == 0, 0, -ws * f(wd)) for f in (np.cos, np.sin)); Z = {t: (T[i], V[i], U[i]) for i, t in enumerate(H)}
    with Pool(4) as p: L = dict(p.map(one, H, chunksize=16))
    FN = [n for n in sorted(set(Q.station)) if n in at]; FX = np.array([at[n] for n in FN]); o = []
    dist = {t: cKDTree(v[0]).query(FX)[0] if v else np.full(len(FN), np.inf) for t, v in L.items()}; ix = {n: i for i, n in enumerate(FN)}
    for c in C.itertuples():
        q = Q[(Q.sign == c.sign) & (Q.t >= c.start) & (Q.t <= c.end)]; u = v = 0
        for r in q.itertuples(): x = P[r.station].loc[r.t]; u -= x.ws * np.sin(np.radians(x.wd)); v -= x.ws * np.cos(np.radians(x.wd))
        w = np.degrees(np.arctan2(-u, -v)) % 360; h = pd.date_range(c.start, c.end, freq='h'); m = [min(dist[r.t][ix[r.station]], dist[r.t - h1][ix[r.station]]) for r in q.itertuples() if r.station in ix]; base = [np.minimum(dist[t], dist[t - h1]) for t in q.t]
        ev = E[(E.start <= c.end) & (E.end >= c.start)].event.tolist()
        o.append(dict(sign=c.sign, start=c.start, end=c.end, n_stn=c.n_stn, wind=round(w), hours=len(h), line=sum(L[t] is not None for t in h), all3=sum(t in ALL3 for t in h), near=np.mean(np.array(m) <= NEAR), base=np.mean(np.array(base) <= NEAR), event='・'.join(map(str, ev))))
    O = pd.DataFrame(o); O['type'] = np.where(O.sign > 0, np.select([O.wind.between(90, 180), O.wind.between(180, 240), O.wind.between(270, 360) | (O.wind == 0)], ['暖 南東(WsE)', '暖 南西(Wsw)', '暖 北西(WNw)'], '暖 その他'), np.select([(O.wind >= 270) | (O.wind < 22.5), O.wind < 67.5, O.wind < 180], ['寒 北西〜北(CNw)', '寒 北東(CNE)', '寒 東寄り(CE)'], '寒 その他')); O.to_csv(f'{D}/fujibe_line_check.csv', index=False, float_format='%.2f')
    f = lambda g: pd.Series(dict(候補=len(g), 線が1時間以上=(g.line > 0).sum(), 線が半分以上=(g.line >= g.hours / 2).sum(), 位置も半分以上合う=(g.near >= .5).sum(), 通過の地点が合う割合=g.near.mean().round(2), 全地点の目安=g.base.mean().round(2), 三条件が1時間以上=(g.all3 > 0).sum(), 今の事例と重なる=(g.event != '').sum()))
    pd.options.display.width = 250; pd.options.display.unicode.east_asian_width = True; print(O.groupby('type').apply(f).to_string()); print(O.groupby('sign').apply(f).to_string()); print(f(O).to_string())
    cov = {e for s in O.event for e in s.split('・') if e}; print('今の事例のうち藤部の候補と重なる', len(cov), '/', len(E))
