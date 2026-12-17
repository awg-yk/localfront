"""条件を切り替えて見るページ(3_explorer/page)のためのデータを作る。

A: 航空気象(羽田・成田の10分値の風向急変)。条件の軸 = 風向差 60・90・120° × 急変後の風速 5・7.5・10 m/s
   × 変化にかかる時間 10・30・60分以内 × 継続時間 30・60分以上(54通り、2地点)。
   急変の判定(1_haneda_narita/scripts/detect.py を一般化):
     前の窓 = 変化の前の30分(3点)、後の窓 = 変化の後の継続時間(3点または6点)。前の窓の終わりから後の窓の始まりまでが
     「変化にかかる時間」(10分以内 = となり合う点、30分以内 = 間に2点、60分以内 = 間に5点)。
     1. 前の窓と後の窓のベクトル平均の風向の差が風向差以上  2. 後の窓のすべての点が、前の平均風向から風向差以上離れている
     3. 後の窓の平均風速が急変後の風速以上。60分以内に続く候補は1事例にまとめる。
   出すもの: 1年あたりの事例数、月別・時刻別(1年あたり)、急変前後の風向(16方位)の組の数、
   B のそれぞれの条件で「局地前線の事例の期間中に起きた急変」の割合(11〜3月、2009/10〜2024/25 冬)。
   比べる目安として、B の事例の期間が11〜3月の全時間に占める割合(time_frac)も出す。
B: 局地前線(格子法、2_kanto_front/data/nm_runs.npz の候補ライン)。条件の軸 = 温度傾度 上位10・5・3% × 長さ 30・50・80 km
   × 風の差 1・2・3 m/s × 継続時間 3・6・9時間(81通り)。
   出すもの: 1冬あたりの事例数、月別・開始時刻別(1冬あたり)、継続時間の分布、0.05°セルごとの事例数(地図)。
出力: 3_explorer/page/data.json
使い方: python3 make_explorer_data.py <リポジトリの根>
"""
import sys, json, itertools
import numpy as np, pandas as pd

ROOT = sys.argv[1]
sys.path.insert(0, f'{ROOT}/2_kanto_front/scripts')
from kanto_grid_cells import event_spans
from kanto_grid_cells_count import NX, NY, CLAT, CLON

# ---------------- B: 局地前線 ----------------
R = np.load(f'{ROOT}/2_kanto_front/data/nm_runs.npz')
runs = pd.DataFrame({k: R[k] for k in ('t', 'k', 'len', 'dv')}); runs['t'] = pd.to_datetime(runs.t)
off = np.r_[0, np.cumsum(R['ncell'])]; CELLS = R['cells']
IDX = pd.date_range('2009-11-01 01:00', '2025-04-01 00:00', freq='h'); INW = IDX.month.isin([11, 12, 1, 2, 3]); NWIN = 16
B_AX = dict(pct=['10%', '5%', '3%'], L=[30, 50, 80], dv=[1, 2, 3], dur=[3, 6, 9])
DBINS = [(3, 6), (7, 9), (10, 12), (13, 18), (19, 10 ** 4)]
B, B_front = {}, {}
used = np.zeros(NY * NX, bool)
maps = {}
for k, L, dv, dur in itertools.product(range(3), B_AX['L'], B_AX['dv'], B_AX['dur']):
    r = runs[(runs.k == k) & (runs.len >= L) & (runs.dv >= dv)]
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
    B_front[key] = pd.Series(inev, index=IDX)
    print('B', key, len(st), flush=True)
cell_idx = np.flatnonzero(used)
for key in B:
    B[key]['map'] = maps[key][cell_idx].tolist()
cells = [[round(float(CLAT[i // NX]), 3), round(float(CLON[i % NX]), 3)] for i in cell_idx]

# ---------------- A: 航空気象(羽田・成田) ----------------
def angdiff(a, b):
    return np.abs((a - b + 180) % 360 - 180)


def detect(df, diff, ws_min, gap, m, nb=3, merge=6):
    th = np.deg2rad(df.wdir.values); x, y = np.cos(th), np.sin(th)
    s = pd.DataFrame({'x': x, 'y': y, 'ws': df.ws.values}, index=df.index)
    rb = s.rolling(nb, min_periods=nb).mean(); ra = s.rolling(m, min_periods=m).mean()
    bd = (np.rad2deg(np.arctan2(rb.y.shift(gap + 1), rb.x.shift(gap + 1))) % 360)
    ad = (np.rad2deg(np.arctan2(ra.y.shift(-(m - 1)), ra.x.shift(-(m - 1)))) % 360)
    aws = ra.ws.shift(-(m - 1))
    cond = angdiff(ad, bd) >= diff
    for j in range(m):
        cond &= angdiff(df.wdir.shift(-j), bd) >= diff
    cond &= aws >= ws_min
    cand = np.flatnonzero(cond.fillna(False).values)
    starts, bdir, adir = [], [], []
    last = -10 ** 9
    for i in cand:
        if i - last > max(merge, gap + m):
            starts.append(i); bdir.append(bd.iloc[i]); adir.append(ad.iloc[i])
        last = i
    return df.index[starts], np.array(bdir), np.array(adir)


A_AX = dict(diff=[60, 90, 120], ws=[5.0, 7.5, 10.0], gap=[0, 2, 5], m=[3, 6])
A = {}
for stn in ('haneda', 'narita'):
    df = pd.read_pickle(f'{ROOT}/1_haneda_narita/data/{stn}_clean.pkl')
    df = df.asfreq('10min')
    valid = df.wdir.notna() & df.ws.notna()
    years = valid.sum() / (6 * 24 * 365.25)
    mon_years = np.array([valid[df.index.month == mo].sum() / (6 * 24 * 365.25 / 12) for mo in range(1, 13)])
    A[stn] = dict(years=round(float(years), 2), period=f'{df.index[0]:%Y-%m}〜{df.index[-1]:%Y-%m}', combos={})
    for diff, wsm, gap, m in itertools.product(A_AX['diff'], A_AX['ws'], A_AX['gap'], A_AX['m']):
        t, bd, ad = detect(df, diff, wsm, gap, m)
        t = pd.DatetimeIndex(t)
        b16 = (np.rint(bd / 22.5).astype(int) % 16); a16 = (np.rint(ad / 22.5).astype(int) % 16)
        tr = np.zeros((16, 16), int); np.add.at(tr, (b16, a16), 1)
        th = t.floor('h')
        win = (th >= IDX[0]) & (th <= IDX[-1]) & th.month.isin([11, 12, 1, 2, 3])
        tw = th[win]
        frac = {}
        for key, fr in B_front.items():
            frac[key] = round(float(fr.reindex(tw).fillna(False).mean() * 100), 1) if len(tw) else None
        A[stn]['combos'][f'{diff}_{wsm}_{gap}_{m}'] = dict(
            n=len(t), per=round(len(t) / years, 2),
            month=[round(float((t.month == mo).sum()) / mon_years[mo - 1], 2) for mo in range(1, 13)],
            hour=[round(float((t.hour == h).sum()) / years, 2) for h in range(24)],
            trans=tr.tolist(), n_winter=int(win.sum()), in_front=frac)
        print('A', stn, diff, wsm, gap, m, len(t), flush=True)

out = dict(B=dict(axes=B_AX, combos=B, cells=cells, nwin=NWIN, thrs=[float(x) for x in R['thrs']]),
           A=dict(axes=A_AX, stations=A))
json.dump(out, open(f'{ROOT}/3_explorer/page/data.json', 'w'), ensure_ascii=False, separators=(',', ':'))
print('done')
