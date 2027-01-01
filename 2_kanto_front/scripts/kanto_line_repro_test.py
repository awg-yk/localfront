"""③(不連続線)が、格子の間隔などの細かい決め方でどれだけ変わるかの試し(2027-01-01、ユーザーの「③は再現が難しいのでは」から)。検出の条件には使わない。
16冬のうち4冬(WIN)だけで、格子の間隔(°)、等温線の間隔(℃)、長さの下限(km)を変えて、①〜③を満たす時刻と事例を、今の決め方と比べる。
使い方: python3 kanto_line_repro_test.py <hourly.pkl> <地点.csv> <data> <出力の接頭辞> <格子 °> <等温線 ℃> <長さ km> [時刻の数(時間を測る試し)]"""
import sys, pickle, time
import numpy as np, pandas as pd
HP, SPT, D, OUT = sys.argv[1:5]; GD, ST, LM = map(float, sys.argv[5:8]); M = int(sys.argv[8]) if len(sys.argv) > 8 else None; WIN = (2011, 2015, 2018, 2022)
import kanto_grid as K
if GD != .05:
    K.LON = np.round(np.arange(139.0, 141.0001, GD), 4); K.LAT = np.round(np.arange(34.9, 37.2001, GD), 4); K.DX, K.DY = GD * K.KX, GD * K.KY; K.GX, K.GY = np.meshgrid((K.LON - 140) * K.KX, (K.LAT - 36) * K.KY)
import kanto_front_line as FL, kanto_profile_runs as PR, kanto_strong_lines as SL
from multiprocessing import Pool
from kanto_profile_eval import events
from kanto_common import load_stations
FL.STEP_T = ST
if __name__ == '__main__':
    f = PR.flags(D); I = f.index; yr = np.where(I.month >= 11, I.year, I.year - 1); z = np.isin(yr, WIN); f = f[z]; H = f.index; on = (f.sea_cho | f.sea_tat).values
    P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = K.station_xy(S, N); g = lambda k: np.array([P[n][k][~P[n].index.duplicated()].reindex(H).values for n in N], float).T; T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); del P
    A, B = np.triu_indices(len(N), 1); k = SL.neighbours(xy); PR.A, PR.B = A[k], B[k]; PR.DS = np.hypot(*(xy[PR.A] - xy[PR.B]).T); PR.T, PR.Vs, PR.Us = T, np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd)); PR.xy, PR.mask, PR.SL = xy, K.make_mask(xy), SL
    if LM != 50: c0 = FL.candidates; FL.candidates = lambda p, *a: c0(p, LM)
    q = np.flatnonzero(on); q = q[:M] if M else q; t0 = time.time()
    with Pool(2) as p:
        o = p.map(PR.one, q, chunksize=16); C = [[] for _ in H]
        for i, x in zip(q, o): C[i] = x
        R = PR.choose(C, on, p) if not M else {}
    print(sys.argv[5:8], len(q), '時刻', round(time.time() - t0), '秒', flush=True)
    if not M: R = {k: v for k, v in R.items() if v[2] == 1}; pickle.dump((H, {H[k]: (v[1], C[k][v[0]]['q'], C[k][v[0]]['len'], C[k][v[0]]['c1']) for k, v in R.items()}), open(f'{OUT}_{GD}_{ST}_{LM:.0f}.pkl', 'wb'))
