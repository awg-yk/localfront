"""11〜3月のすべての時刻に、前線形成関数の線を引く(検出 kanto_profile_events.py が読む)。ほかに、毎時の風の指標(flags)を作る関数。
線 = 前線形成関数の帯の真ん中を通る線のうち、前線形成関数 > 0 の部分(温度傾度のしきい値は、2026-12-28 から使わない)(kanto_front_line.py)。30 km 以上の線を残す(型の向きの条件はかけない)。
  2026-12-24 までは、熊谷の上下の風の形を満たす時刻だけで、上位30%・40%の線も書き出していた(b96880c:archive/4_condition_tests/ の古い試しは、そのファイルを使う。作り直すには、git の履歴 8269a41 のこのスクリプトを使う)。
出力: <data>/profile_runs.csv.gz(線ごと: 時刻、しきい値、型 ty、長さ、傾度、dv・de = 線を寒気側から暖気側へ越えるときの南風・東風成分の増え方、位置、nx・ny = 暖かい側を向く単位ベクトルの平均)、profile_runs_cells.npz
使い方: python3 kanto_profile_runs.py <hourly.pkl> <stations.csv> <data>"""
import sys, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd
import kanto_grid as K, kanto_front_line as FL
from kanto_common import load_stations
PCT = (100,)   # 温度傾度のしきい値(上位何%か)。100 = しきい値なし(2026-12-28 から。それまで 20)
SEA = 5   # 海からの風の下限(m/s。藤部 1990・1992)
SEA_DIR = dict(cho=(22.5, 225), tat=(90, 247.5))   # 海からの風の向き: 銚子 北北東〜南西、館山 東〜西南西
SEA_S = 2   # 以前の条件の館山の風速(m/s)。今は使わない(archive の試し用)


def threshold(D, pct=100):
    """11〜3月の全格子・全時刻の温度傾度の上位 pct% の値(℃/100 km)。100 = しきい値なし(0。今の条件)、20 = 2026-12-28 までの条件(13.0)"""
    if pct >= 100: return 0.0
    h = np.load(f'{D}/nm_grad_hist.npz'); a, b = h['hist'], h['bins']; a = a.sum(0) if a.ndim > 1 else a; return float(b[np.searchsorted(np.cumsum(a) / a.sum(), 1 - pct / 100)])


def flags(D): return flags_of(pd.read_csv(f'{D}/profile_hourly.csv.gz', index_col=0, parse_dates=True))


def cold_layer(P):
    """熊谷の寒気の層 = 下(300 m)から続く北風の層。dep = 層の上端の高さ(m、なければ0、10高度のうち観測が4未満なら欠測)、cu = 層の中の東西の風の平均(正 = 西風、つまり北西寄り。負 = 北東寄り)"""
    Z = np.arange(300, 3001, 300); U, V = (P[[f'kum_{c}{z}' for z in Z]].values for c in 'uv'); dep = np.full(len(P), np.nan); cu = dep.copy()
    for i in range(len(P)):
        ok = np.isfinite(V[i]); d = -1
        if ok.sum() < 4: continue
        for k in np.flatnonzero(ok):
            if V[i, k] >= 0: break
            d = k
        dep[i] = 0 if d < 0 else Z[d]
        if d >= 0: cu[i] = U[i, :d + 1][ok[:d + 1]].mean()
    return dep, cu


def turning(P):
    """熊谷の300〜3000 m の風向の回り(°)。風速 2 m/s 以上の高度だけで、隣り合う高度の風向の差を下から足す。正 = 時計回り(暖気移流)、負 = 反時計回り(寒気移流)。3高度未満なら欠測"""
    U, V = (P[[f'kum_{c}{z}' for z in range(300, 3001, 300)]].values for c in 'uv'); a = np.where(np.hypot(U, V) >= 2, np.degrees(np.arctan2(-U, -V)) % 360, np.nan); o = np.full(len(P), np.nan)
    for i in range(len(P)):
        q = a[i, np.isfinite(a[i])]
        if len(q) >= 3: o[i] = ((np.diff(q) + 180) % 360 - 180).sum()
    return o


def sea_wind(P, k):
    """銚子(k = cho)か館山(tat)に、海からの SEA m/s 以上の風がある時刻。向きは16方位なので、成分の丸めで境がずれないように 5° の余裕をとる"""
    a, b = SEA_DIR[k]; w = np.degrees(np.arctan2(-P[f'{k}_u'], -P[f'{k}_v'])) % 360; return (P[f'{k}_ws'] >= SEA) & (((w - a + 5) % 360) <= b - a + 10)


def flags_of(P):
    """sea_cho・sea_tat = 銚子・館山の海からの風(検出に使う)、dep・turn = 熊谷の寒気の層の厚さと上空への風向の回り(総観規模の前線の形を外すのに使う)。
    ほか(kat, kum, sfc, sea_s, sea_e など)は、以前の条件や比べる試しに使う値"""
    dep, cu = cold_layer(P)
    mx = lambda s, a, b: P[[f'{s}_v{z}' for z in range(a, b + 1, 300)]].max(axis=1)
    return pd.DataFrame(dict(kat=mx('kat', 600, 1500), katm=P[[f'kat_v{z}' for z in range(600, 1501, 300)]].mean(axis=1), kat_low=P[['kat_v600', 'kat_v900']].mean(axis=1), kum=mx('kum', 900, 2700), kum_low=P[['kum_v300', 'kum_v600']].mean(axis=1), sfc=P.sfc_v, sfcu=P.sfc_u, dep=dep, cu=cu, turn=turning(P), sea_cho=sea_wind(P, 'cho'), sea_tat=sea_wind(P, 'tat'), sea_e=-P.cho_u, sea_s=(P.tat_ws >= SEA_S) & (P.tat_v >= 0)))


def one(i):
    F = K.interp(xy, T[i], mask); V = K.interp(xy, Vs[i], mask); U = K.interp(xy, Us[i], mask)
    return [(H[i], PCT[r['k']], r['ty'], r['len'], r['G'], r['dv'], r['de'], r['lat'], r['lon'], r['nx'], r['ny'], FL.cells(r['xy'])) for r in FL.lines(F, V, U, THR, 30, check=False)]


if __name__ == '__main__':
    HP, SPT, D = sys.argv[1:4]; f = flags(D); H = f.index; print('時刻', len(H))
    A = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in A]; xy = K.station_xy(S, N); mask = K.make_mask(xy); g = lambda k: np.array([A[n][k][~A[n].index.duplicated()].reindex(H).values for n in N]).T; T, ws, wd = g('temp'), g('ws'), np.radians(g('wd'))
    Vs, Us = np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd)); del A
    THR = [threshold(D, p) for p in PCT]; print('しきい値', dict(zip(PCT, np.round(THR, 1))))
    with Pool(4) as p: R = [x for r in p.imap(one, range(len(H)), chunksize=32) for x in r]
    d = pd.DataFrame([x[:11] for x in R], columns=['t', 'pct', 'ty', 'len', 'G', 'dv', 'de', 'lat', 'lon', 'nx', 'ny']); d.round(3).to_csv(f'{D}/profile_runs.csv.gz', index=False); np.savez_compressed(f'{D}/profile_runs_cells.npz', n=[len(x[11]) for x in R], cells=np.concatenate([x[11] for x in R]).astype(np.int32)); print(len(d), '線のある時刻', d.t.nunique())
