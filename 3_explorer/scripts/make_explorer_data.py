"""条件を切り替えて見るページ(3_explorer/page)のためのデータを作る。

局地前線(格子法、2_kanto_front/data/nm_runs.npz の候補ライン)。条件の軸 = 温度傾度 上位10・5・3% × 長さ 30・50・80 km
   × 風の差 1・2・3 m/s × 継続時間 3・6・9時間(81通り)。
   風の差: 暖かい側の南風成分(dv)か東風成分(de)のどちらかが、冷たい側より選んだ値以上大きい(2026-12-21 から。
   関東では海が南と東にあるため)。
   出すもの: 1冬あたりの事例数、月別・開始時刻別(1冬あたり)、継続時間の分布、0.05°セルごとの事例数(地図)。
(以前あった A 風向急変(羽田・成田)は、2026-12-21 にページから外した。)
出力: 3_explorer/page/data.json
使い方: python3 make_explorer_data.py <リポジトリの根>
"""
import sys, json, itertools
import numpy as np, pandas as pd

ROOT = sys.argv[1]
sys.path.insert(0, f'{ROOT}/2_kanto_front/scripts')
from kanto_grid_cells import event_spans
from kanto_grid_cells_count import NX, NY, CLAT, CLON

R = np.load(f'{ROOT}/2_kanto_front/data/nm_runs.npz')
runs = pd.DataFrame({k: R[k] for k in ('t', 'k', 'len', 'dv', 'de')}); runs['t'] = pd.to_datetime(runs.t)
off = np.r_[0, np.cumsum(R['ncell'])]; CELLS = R['cells']
IDX = pd.date_range('2009-11-01 01:00', '2025-04-01 00:00', freq='h'); INW = IDX.month.isin([11, 12, 1, 2, 3]); NWIN = 16
B_AX = dict(pct=['10%', '5%', '3%'], L=[30, 50, 80], dv=[1, 2, 3], dur=[3, 6, 9])
DBINS = [(3, 6), (7, 9), (10, 12), (13, 18), (19, 10 ** 4)]
B = {}
used = np.zeros(NY * NX, bool)
maps = {}
for k, L, dv, dur in itertools.product(range(3), B_AX['L'], B_AX['dv'], B_AX['dur']):
    r = runs[(runs.k == k) & (runs.len >= L) & ((runs.dv >= dv) | (runs.de >= dv))]   # 南風成分か東風成分の差
    front = pd.Series(IDX.isin(r.t.unique()) & INW, index=IDX)
    spans = event_spans(front, dur, 1)
    by_t = r.groupby('t').indices; rows = r.index.values
    ev = np.zeros(NY * NX, int); st, du = [], []
    inev = np.zeros(len(IDX), bool)
    for a, b in spans:
        sel = [rows[i] for tt in pd.date_range(a, b, freq='h') for i in by_t.get(tt, [])]
        if sel:
            ev[np.unique(np.concatenate([CELLS[off[i]:off[i + 1]] for i in sel]))] += 1
        st.append(a); du.append(int((b - a) / pd.Timedelta('1h')) + 1)
        inev[IDX.get_loc(a):IDX.get_loc(b) + 1] = True
    st = pd.DatetimeIndex(st); du = np.array(du)
    key = f'{k}_{L}_{dv}_{dur}'
    B[key] = dict(n=len(st), per=round(len(st) / NWIN, 2),
                  month=[round(float((st.month == m).sum()) / NWIN, 2) for m in (11, 12, 1, 2, 3)],
                  hour=[round(float((st.hour == h).sum()) / NWIN, 3) for h in range(24)],
                  dur=[int(((du >= lo) & (du <= hi)).sum()) for lo, hi in DBINS],
                  dur_med=float(np.median(du)) if len(du) else None,
                  time_frac=round(float(inev[INW].mean() * 100), 2))
    maps[key] = ev; used |= ev > 0
    print('B', key, len(st), flush=True)
cell_idx = np.flatnonzero(used)
for key in B:
    B[key]['map'] = maps[key][cell_idx].tolist()
cells = [[round(float(CLAT[i // NX]), 3), round(float(CLON[i % NX]), 3)] for i in cell_idx]

out = dict(B=dict(axes=B_AX, combos=B, cells=cells, nwin=NWIN, thrs=[float(x) for x in R['thrs']]))
json.dump(out, open(f'{ROOT}/3_explorer/page/data.json', 'w'), ensure_ascii=False, separators=(',', ':'))
print('done')
