"""1地点の10分ごとの気温の変化を、前線の動く速さで割って、水平の温度傾度に直す(試し、2026-12-27、ユーザーの案)。2023/24冬だけ。検出の条件には使わない。
通過: 毎正時の前線ライン(時別値)から見た地点の距離 s(暖かい側が正、線の端より外は使わない)の符号が、続く2つの正時の間で変わったとき。速さ c = その1時間の s の変化(km/h)
傾度: 通過の時刻(s を時間で直線補間して0になる時刻)の前後1時間の中で、前線が W km 動く時間(W / c)ごとの気温差の一番大きいもの(暖気が進むときは昇温、寒気が進むときは降温)を W で割る [℃/10 km]
比べる相手: 同じ地点・同じ事例で、線が15 km 以上離れている時刻に、同じ長さの時間で同じ計算(夜の冷え込み・日中の昇温などの、前線でない変化)
使い方: python3 kanto_time_gradient.py <10分値.pkl> <地点.csv> <event_exclusions.csv> <出力.csv>"""
import sys, pickle
import numpy as np, pandas as pd
import kanto_grid as K, kanto_front_line as FL
from kanto_common import load_stations
H, M = pd.Timedelta('1h'), pd.Timedelta('10min')


def lines(t):
    g = lambda q: np.array([A[n][q].get(t, np.nan) for n in N], float); ws, wd = g('ws'), np.radians(g('wd')); V, U = (np.where(ws == 0, 0.0, -ws * f(wd)) for f in (np.cos, np.sin)); return FL.lines(*(K.interp(xy, q, mask) for q in (g('temp'), V, U)), [13.0])


def dist(L):
    o = np.full(len(N), np.nan); b = np.full(len(N), np.inf)
    for m in L:
        q, n = m['xy'], m['wn']; d = np.hypot(xy[:, None, 0] - q[None, :, 0], xy[:, None, 1] - q[None, :, 1]); j = d.argmin(1); s = d.min(1) * np.sign(((xy - q[j]) * n[j]).sum(1)); k = (j > 1) & (j < len(q) - 2) & (d.min(1) < b); o[k], b[k] = s[k], d.min(1)[k]
    return o


def rate(T, t0, c, W):
    """t0 の前後1時間の中で、前線が W km 動く時間ごとの気温差(c の符号の向き)の最大 / W × 10"""
    k = max(int(round(W / abs(c) * 6)), 1); x = T.reindex(pd.date_range(t0 - H, t0 + H, freq=M)).values
    if k >= len(x): return np.nan
    d = (x[k:] - x[:-k]) * np.sign(c); w = k / 6 * abs(c); return np.nanmax(d) / w * 10 if np.isfinite(d).mean() > .8 else np.nan


if __name__ == '__main__':
    A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); N = [n for n in S if n in A]; xy = K.station_xy(S, N); mask = K.make_mask(xy); E = pd.read_csv(sys.argv[3], parse_dates=['start', 'end']); E = E[(E.event <= 300) & E.excluded.isna() & (E.start >= '2023-11-01') & (E.start < '2024-04-01')]; o, far = [], []
    for e in E.itertuples():
        I = pd.date_range(e.start, e.end, freq='h'); Q = np.array([dist(lines(t)) for t in I])
        for i in range(len(I) - 1):
            for k in np.flatnonzero(np.isfinite(Q[i]) & np.isfinite(Q[i + 1])):
                a, b = Q[i, k], Q[i + 1, k]
                if a * b < 0 and abs(b - a) < 40: t0 = (I[i] + H * (a / (a - b))).round('10min'); T = A[N[k]].temp; h = T.get(I[i + 1], np.nan) - T.get(I[i], np.nan); o.append((e.event, N[k], t0, b - a, h, *[rate(T, t0, b - a, W) for W in (10, 5, 2.5)]))
                elif min(abs(a), abs(b)) >= 15 and a * b > 0: far.append((e.event, N[k], I[i] + H / 2, np.sign(a)))
    P = pd.DataFrame(o, columns='event st t c dT1h g10 g5 g2'.split()); P['h1'] = P.dT1h / P.c * 10; f = pd.DataFrame(far, columns='event st t s'.split()); r = np.random.default_rng(0)
    for i in P.index:
        q = f[(f.event == P.event[i]) & (f.st == P.st[i])]; q = q if len(q) else f[f.event == P.event[i]]
        if len(q): z = q.iloc[r.integers(len(q))]; P.loc[i, ['c10', 'c5', 'c2']] = [rate(A[z.st].temp, z.t.round('10min'), P.c[i], W) for W in (10, 5, 2.5)]
    P.round(3).to_csv(sys.argv[4], index=False); print('事例', len(E), '通過', len(P), '事例数', P.event.nunique(), '速さ', P.c.abs().describe()[['25%', '50%', '75%']].round(1).to_dict())
    for n, q in (('5 km/h 以上', P[P.c.abs() >= 5]), ('10 km/h 以上', P[P.c.abs() >= 10]), ('5 km/h 以上・暖気が進む', P[P.c >= 5]), ('5 km/h 以上・寒気が進む', P[P.c <= -5]), ('5 km/h 未満', P[P.c.abs() < 5])): print(n, len(q), '向きの合う1時間の変化', round((q.dT1h * q.c > 0).mean(), 2), ' 中央値 [℃/10 km]', q[['h1', 'g10', 'g5', 'g2', 'c10', 'c5', 'c2']].median().round(1).to_dict(), ' g10が5以上', round((q.g10 >= 5).mean(), 2), 'その相手', round((q.c10 >= 5).mean(), 2))
