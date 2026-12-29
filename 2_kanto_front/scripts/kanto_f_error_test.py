"""観測の誤差だけで、前線形成関数(F)がどれだけばらつくか(2026-12-29。F の小さい所を描かない根拠を、人が決めた値でなく観測の誤差から決められるか)。
事例の時刻から ST 時刻おきに選び、観測値に誤差を足して F を N 回計算し直し、格子ごとの標準偏差 σ を求める。「F > 0 と95%の確かさで言える」下限 = 1.645σ(片側)。
誤差: 丸め = 公開値の刻み(気温 0.1 ℃、風速 0.1 m/s、風向 16方位 = ±11.25°の一様)。測器 = 丸め + 気温・風速の測器の誤差(TE ℃、WE m/s。正規分布の2σとみなす)。
補間とならしは観測値の一次式なので、地点ごとの単位の応答を先に作っておき、誤差の場をかけ算で作る。
使い方: python3 kanto_f_error_test.py <hourly.pkl> <地点.csv> <data> [ST]"""
import sys
from multiprocessing import Pool
import numpy as np, pandas as pd
import kanto_grid as K, kanto_front_line as FL
from kanto_line_method_compare import load, val
N, TE, WE = 200, .5, .5
def one(i):
    T, V, U = (C[k][i] for k in 'TVU'); ok = np.isfinite(T) & np.isfinite(V) & np.isfinite(U)
    if ok.mean() < .9: return None
    G = [K.interp(C['xy'], C[k][i], C['mask']) for k in 'TVU']; S = [FL.smooth(g, FL.SIG) for g in G]; F0 = FL.frontogenesis(*S); L = FL.lines(*G, 0, pick=PK[C['H'][i]]) if C['H'][i] in PK else []
    if not L: return None
    r = np.random.default_rng(i); s = np.hypot(U, V); d = np.arctan2(-U, -V); o = []; q = L[0]['xy']; j = np.unique(FL.cells(q)); f0 = F0.ravel()[j]
    for te, we in ((0, 0), (TE, WE)):
        e = []
        for _ in range(N):
            dt = r.uniform(-.05, .05, len(T)) + r.normal(0, te / 2, len(T)); s1 = np.where(s > 0, np.maximum(s + r.uniform(-.05, .05, len(T)) + r.normal(0, we / 2, len(T)), 0), 0); d1 = d + np.radians(r.uniform(-11.25, 11.25, len(T))); X = [np.nan_to_num(x) for x in (dt, -s1 * np.cos(d1) - V, -s1 * np.sin(d1) - U)]
            e.append(FL.frontogenesis(*(a + (M @ x).reshape(a.shape) for a, x in zip(S, X))).ravel()[j])
        o.append(np.std(e, 0))
    return np.c_[f0, o[0], o[1]]
if __name__ == '__main__':
    C = load(*sys.argv[1:4]); PK = FL.picks(sys.argv[3]); ST = int(sys.argv[4]) if len(sys.argv) > 4 else 12; n = len(C['xy']); M = np.stack([FL.smooth(K.interp(C['xy'], e, C['mask']), FL.SIG).ravel() for e in np.eye(n)], 1)
    a = C['T'][5]; a = np.where(np.isfinite(a), a, np.nanmean(a)); print('一次式の確かめ(差の最大)', np.nanmax(abs(M @ a - FL.smooth(K.interp(C['xy'], a, C['mask']), FL.SIG).ravel())).round(6))
    with Pool(2) as p: R = [x for x in p.imap(one, range(0, len(C['H']), ST), chunksize=4) if x is not None]
    Z = np.concatenate(R); Z = Z[np.isfinite(Z).all(1)]; print('時刻', len(R), '線の上の格子', len(Z)); e = [-9, 0, .5, 1, 1.5, 2, 3, 5, 10, 99]
    print(pd.DataFrame([dict(F=f'{a}〜{b}', 割合=100 * m.mean(), **{f'{n_}{w}': fn(Z[m, c]) for c, n_ in ((1, '丸め'), (2, '測器')) for w, fn in (('σ', np.median), ('の95%下限', lambda x: 1.645 * np.median(x)))}, **{f'{n_} 0より大きいと言える%': 100 * np.mean(Z[m, 0] > 1.645 * Z[m, c]) for c, n_ in ((1, '丸め'), (2, '測器'))}) for a, b in zip(e, e[1:]) for m in [(Z[:, 0] > a) & (Z[:, 0] <= b)]]).round(2).to_string())
    for c, n_ in ((1, '丸め'), (2, '測器')):
        g = np.arange(0, 5, .1); h = [np.mean((Z[:, 0] > x) & (Z[:, 0] <= x + .3) & (Z[:, 0] > 1.645 * Z[:, c])) / max(np.mean((Z[:, 0] > x) & (Z[:, 0] <= x + .3)), 1e-9) for x in g]; print(n_, '半分以上の格子で F > 0 と言える F の大きさ', round(g[int(np.argmax(np.array(h) >= .5))] + .15, 2))
