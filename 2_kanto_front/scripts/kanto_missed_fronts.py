"""羽田・成田の10分値の風向急変のうち、時別値の格子法(局地前線 B)が見逃している「前線らしい急変」がどれだけあるかを調べる。

1. 急変: kanto_airport_share.py と同じ基本条件(風向差90°以上・急変後5 m/s以上・10分以内・30分以上継続)、11〜3月(2009/10〜2024/25冬)。
2. 前線らしい急変: 北寄り→南寄り(急変前の南風成分<0、後>0)で前後60分の平均気温が DT ℃以上上がる、
   または南寄り→北寄りで DT ℃以上下がるもの(DT = 1, 2, 3 ℃で比べる)。
3. 前線らしい急変を、時別値の前線検出と照らし合わせて4つに分ける(急変の時刻の前後1時間を見る)。
   (a) B の事例(基本条件: 上位5%・50 km・2 m/s・3時間)の期間中
   (b) B の事例ではないが、空港から20 km以内に候補の前線ライン(上位5%・50 km・2 m/s、継続時間の条件なし)がある
       → 継続時間が3時間に届かないなど、事例の条件で外れた
   (c) 条件をゆるめた候補ライン(上位10%・30 km・1 m/s)なら20 km以内にある → 温度傾度・長さ・風の差の条件で外れた
   (d) どの候補ラインも20 km以内にない → 時別値の格子法では見えていない
   (d) について、空港の時別値(正時の値)で、気温と風の変化が見えているかも調べる。
使い方: python3 kanto_missed_fronts.py <リポジトリの根> <hourly.pkl>   出力: 2_kanto_front/data/missed_fronts.csv, missed_fronts_summary.md
"""
import sys, pickle
import numpy as np, pandas as pd
ROOT, HP = sys.argv[1], sys.argv[2]
sys.path.insert(0, f'{ROOT}/2_kanto_front/scripts')
from kanto_grid_cells import event_spans
from kanto_grid_cells_count import NX, CLAT, CLON

AIR = {'haneda': ('羽田', 35.553333, 139.780000), 'narita': ('成田', 35.763333, 140.385000)}
IDX = pd.date_range('2009-11-01 01:00', '2025-04-01 00:00', freq='h'); INW = IDX.month.isin([11, 12, 1, 2, 3])

# ---- 時別値の前線 ----
R = np.load(f'{ROOT}/2_kanto_front/data/nm_runs.npz')
runs = pd.DataFrame({k: R[k] for k in ('t', 'k', 'len', 'dv', 'de')}); runs['t'] = pd.to_datetime(runs.t)
off = np.r_[0, np.cumsum(R['ncell'])]; CELLS = R['cells']
base = runs[(runs.k == 1) & (runs.len >= 50) & ((runs.dv >= 2) | (runs.de >= 2))]
front = pd.Series(IDX.isin(base.t.unique()) & INW, index=IDX)
inev = pd.Series(False, index=IDX)
for a, b in event_spans(front, 3, 1):
    inev[a:b] = True
loose = runs[(runs.k == 0) & (runs.len >= 30) & ((runs.dv >= 1) | (runs.de >= 1))]
KX, KY = 111.2 * np.cos(np.radians(35.6)), 111.2
def near_hours(sel, lat, lon, dmax=20):
    """候補ラインのセルが空港から dmax km 以内にある時刻の集合"""
    out = set()
    for i, t in zip(sel.index, sel.t):
        c = CELLS[off[i]:off[i + 1]]
        d = np.hypot((CLAT[c // NX] - lat) * KY, (CLON[c % NX] - lon) * KX)
        if d.min() <= dmax: out.add(t)
    return out

# ---- 10分値の急変 ----
def angdiff(a, b):
    return np.abs((a - b + 180) % 360 - 180)


def detect(df, diff=90, ws_min=5.0, gap=0, m=3, nb=3, merge=6):
    th = np.deg2rad(df.wdir.values); x, y = np.cos(th), np.sin(th)
    s = pd.DataFrame({'x': x, 'y': y, 'ws': df.ws.values}, index=df.index)
    rb = s.rolling(nb, min_periods=nb).mean(); ra = s.rolling(m, min_periods=m).mean()
    bd = (np.rad2deg(np.arctan2(rb.y.shift(gap + 1), rb.x.shift(gap + 1))) % 360)
    ad = (np.rad2deg(np.arctan2(ra.y.shift(-(m - 1)), ra.x.shift(-(m - 1)))) % 360)
    cond = angdiff(ad, bd) >= diff
    for j in range(m):
        cond &= angdiff(df.wdir.shift(-j), bd) >= diff
    cond &= ra.ws.shift(-(m - 1)) >= ws_min
    cand = np.flatnonzero(cond.fillna(False).values); starts = []; last = -10 ** 9
    for i in cand:
        if i - last > max(merge, gap + m): starts.append(i)
        last = i
    return df.index[starts], bd.values[starts], ad.values[starts]


A = pickle.load(open(HP, 'rb'))
rows = []
for stn, (jp, lat, lon) in AIR.items():
    df = pd.read_pickle(f'{ROOT}/1_haneda_narita/data/{stn}_clean.pkl').asfreq('10min')
    t, bd, ad = detect(df, 90, 5.0, 0, 3)
    nb = near_hours(base, lat, lon); nl = near_hours(loose, lat, lon)
    H = A[jp]
    T = df.temp.values; pos = df.index.get_indexer(t)
    for ti, p, b, a in zip(t, pos, bd, ad):
        th = ti.floor('h')
        if not (IDX[0] <= th <= IDX[-1]) or th.month not in (11, 12, 1, 2, 3): continue
        win = [th + pd.Timedelta(hours=h) for h in (-1, 0, 1)]
        vb, va = -np.cos(np.radians(b)), -np.cos(np.radians(a))
        kind = 'N→S' if (vb < 0 < va) else ('S→N' if (va < 0 < vb) else 'その他')
        dT = np.nanmean(T[p:p + 6]) - np.nanmean(T[p - 6:p])
        # 急変後の風向が2時間後も続くか(急変後の平均風向から67.5°以内)
        later = df.wdir.values[p + 9:p + 15]
        keep = bool(np.nanmean(np.abs((later - a + 180) % 360 - 180) <= 67.5) >= 0.5) if len(later) else False
        # 空港の時別値(正時): 前の正時と2時間後の正時の差
        h0, h2 = th, th + pd.Timedelta(hours=2)
        dTh = H.temp.get(h2, np.nan) - H.temp.get(h0, np.nan)
        rows.append(dict(station=jp, t=ti, kind=kind, dir_before=round(b), dir_after=round(a), dT60=round(dT, 2),
                         keep2h=keep, dT_hourly=round(dTh, 1),
                         in_event=any(inev.get(w, False) for w in win),
                         base_line=any(w in nb for w in win), loose_line=any(w in nl for w in win)))
X = pd.DataFrame(rows)
def cls(r):
    if r.in_event: return 'a'
    if r.base_line: return 'b'
    if r.loose_line: return 'c'
    return 'd'
X['class'] = X.apply(cls, axis=1)
X.to_csv(f'{ROOT}/2_kanto_front/data/missed_fronts.csv', index=False)
X.to_pickle('/tmp/claude-0/s/873428040939/scratchpad/missed.pkl')
print(len(X)); print(X.groupby(['station', 'kind']).size())
