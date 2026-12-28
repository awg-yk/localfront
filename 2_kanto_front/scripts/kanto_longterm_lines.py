"""1990年からの35冬(1990/91〜2024/25、11〜3月)で、今と同じ条件の線を引く(場所・月・時刻の結果が長い期間でも同じかの確かめ。2026-12-25、ユーザーの質問)。
地点: 60地点のうち、35冬のどれか1冬でも観測が半分未満の地点は、全期間で使わない(途中から始まった地点が混ざると、見かけの変化が出るため)。使う地点は表示する。
線の引き方・しきい値(温度傾度、前線形成関数)は、今の検出と同じ値を使う(2026-12-25 の結果は、前線形成関数 1 ℃/100 km/時以上のときのもの)。引く時刻は、銚子か館山の海からの風が 5 m/s 以上ある時刻とその前後1時間。
昔(2008年ごろまで)の一般のアメダスの風速は 1 m/s 単位(気象台などは 0.1 m/s 単位)。mode = round は、2009/10 以降の一般のアメダスの風速を 1 m/s 単位に丸めて引く(その影響の確かめ)。
出力: <出力>_runs.csv.gz(線ごと)、<出力>_cells.npz、<出力>_sea.csv.gz(毎時の海からの風の有無)
使い方: python3 kanto_longterm_lines.py <hourly.pkl> <stations.csv> <data> <出力の頭> <long か round> [並列数]"""
import sys, pickle, time
from multiprocessing import Pool
import numpy as np, pandas as pd
import kanto_grid as K, kanto_front_line as FL, kanto_profile_runs as PR
from kanto_common import load_stations


def one(i):
    F, V, U = (K.interp(xy, Z[i], mask) for Z in (T, Vs, Us))
    return [(H[i], r['ty'], r['len'], r['G'], r['dv'], r['de'], r['lat'], r['lon'], r['nx'], r['ny'], FL.cells(r['xy'])) for r in FL.lines(F, V, U, THR, 30, check=False)]


if __name__ == '__main__':
    HP, SPT, D, OUT, MODE = sys.argv[1:6]; NP = int(sys.argv[6]) if len(sys.argv) > 6 else 4
    I = pd.date_range('1990-11-01 00:00', '2025-03-31 23:00', freq='h'); I = I[I.month.isin([11, 12, 1, 2, 3])]; w = np.where(I.month >= 11, I.year, I.year - 1)
    A = pickle.load(open(HP, 'rb')); S = load_stations(SPT); ALL = [n for n in S if n in A]; A = {n: A[n][~A[n].index.duplicated()].reindex(I) for n in ALL}
    ok = pd.DataFrame({n: (A[n].temp.notna() & A[n].ws.notna()).groupby(w).mean() for n in ALL}).min(); N = [n for n in ALL if ok[n] >= .5]; print('使う地点', len(N), ' 使わない', [n for n in ALL if n not in N])
    c = {k: A[s] for k, s in (('cho', '銚子'), ('tat', '館山'))}; P = pd.DataFrame({f'{k}_{q}': v for k, a in c.items() for q, v in (('ws', a.ws), ('u', (-a.ws * np.sin(np.radians(a.wd))).where(a.ws != 0, 0).round(2)), ('v', (-a.ws * np.cos(np.radians(a.wd))).where(a.ws != 0, 0).round(2)))}, index=I)
    s = pd.DataFrame(dict(cho=PR.sea_wind(P, 'cho'), tat=PR.sea_wind(P, 'tat'))).astype(int); s.to_csv(f'{OUT}_sea.csv.gz', index_label='t'); on = s.max(axis=1).values > 0
    if MODE == 'round': on &= I >= '2009-11-01'
    k = np.isin(I.values, np.concatenate([I[on].values + np.timedelta64(d, 'h') for d in (-1, 0, 1)])); H = I[k]; xy = K.station_xy(S, N); mask = K.make_mask(xy); g = lambda q: np.array([A[n][q].values[k] for n in N]).T; T, ws, wd = g('temp'), g('ws'), np.radians(g('wd'))
    if MODE == 'round': am = [j for j, n in enumerate(N) if (A[n].ws[w <= 2006].dropna() % 1 == 0).mean() > .95]; print('丸める地点', len(am)); ws[:, am] = np.floor(ws[:, am] + .5)
    Vs, Us = np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd)); del A; THR = [PR.threshold(D)]; print('時刻', len(I), '→', len(H), 'しきい値', THR, flush=True); t0 = time.time(); R = []
    with Pool(NP) as p:
        for j, r in enumerate(p.imap(one, range(len(H)), chunksize=32)):
            R += r
            if j % 5000 == 0: print(j, round(time.time() - t0), flush=True)
    d = pd.DataFrame([x[:10] for x in R], columns=['t', 'ty', 'len', 'G', 'dv', 'de', 'lat', 'lon', 'nx', 'ny']); d.round(3).to_csv(f'{OUT}_runs.csv.gz', index=False); np.savez_compressed(f'{OUT}_cells.npz', n=[len(x[10]) for x in R], cells=np.concatenate([x[10] for x in R]).astype(np.int32)); print('DONE', len(d), round(time.time() - t0))
