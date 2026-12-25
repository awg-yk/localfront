"""説明用(2026-12-25、ユーザーの質問「F の式の各項は何を表しているか」): 前線ラインの上での、F の3つの項(東西の縮み・横ずれ・南北の縮み)の大きさ。300事例の線のある時刻、毎時の一番長い線。
使い方(2_kanto_front/scripts で): PYTHONPATH=.:<このフォルダ> python3 <このファイル> <hourly.pkl> <stations.csv> <data>"""
from multiprocessing import Pool
import numpy as np, pandas as pd
from kanto_ff_peak_vs_line import field, FL, THR, D, fi, gr


def one(t):
    (F, V, U), _, _ = field(t); L = FL.lines(F, V, U, THR)
    if not L: return None
    T, v, u = (FL.smooth(Z, FL.SIG) for Z in (F, V, U)); Ty, Tx = gr(T); uy, ux = gr(u); vy, vx = gr(v); g = np.hypot(Tx, Ty); r = L[0]['xy'][:, ::-1]; m = lambda Z: np.nanmean(fi(Z)(r)); return dict(東西=m(-Tx * Tx * ux / g * 360), 横ずれ=m(-Tx * Ty * (vx + uy) / g * 360), 南北=m(-Ty * Ty * vy / g * 360), F=m(FL.frontogenesis(T, v, u)), ny=L[0]['ny'], nx=L[0]['nx'])


if __name__ == '__main__':
    X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); X = X[X.excluded.isna()]; H = [t for e in X.itertuples() for t in pd.date_range(e.start, e.end, freq='h')]
    with Pool(4) as p: R = pd.DataFrame([r for r in p.imap_unordered(one, H, chunksize=8) if r])
    print('和と F の差の最大', abs(R.東西 + R.横ずれ + R.南北 - R.F).max()); a = abs(R.ny) > 2 * abs(R.nx); b = abs(R.nx) > 2 * abs(R.ny)
    for n, k in (('全部', a | True), ('東西にのびる線', a), ('南北にのびる線', b), ('斜めの線', ~a & ~b)): q = R[k]; m = q[['東西', '横ずれ', '南北', 'F']].mean(); print(n, len(q), m.round(2).to_dict(), '割合%', (m[:3] / m.F * 100).round(0).to_dict())
