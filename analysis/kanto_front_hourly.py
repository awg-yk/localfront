"""時別値(関東59地点)で、局地前線の「候補時刻」を決まったルールで検出する(試作)。

考え方(先行研究の「南北風成分+1 m/sの等値線」と気温勾配を、隣り合う地点の組で再現できる形にした):
  1. 各地点・各時刻で、南風成分 Vs = -風速*cos(風向) を求める(南風が正、北風が負)。
  2. 隣り合う2地点(距離 DIST_KM 以内)の組 (i, j) が次をすべて満たすとき、その組を「前線ペア」とする。
       - i 側が南風  : Vs_i >= VS_S  (既定 +1.0 m/s)
       - j 側が北風寄り: Vs_j <= VS_N  (既定  0.0 m/s。北風・静穏・風向欠測は除く)
       - i 側が暖かい: T_i - T_j >= DT  (既定 2.0 ℃)
       - i が j より南: lat_i < lat_j(前線は東西に伸びて南北に動く、という前提)
  3. 前線ペアの数が EDGES_MIN 以上の時刻を「前線あり」とする。前線あり時刻が連続する(欠けは GAP 時間まで可)区間を
     1つの事例にし、継続が MIN_HOURS 時間以上のものを残す(先行研究の「5時間以上、1時間の途切れは可」に対応)。
  3b. 暖気の進入の条件(SH_MIN > 0 のとき): その時刻の SH_HOURS 時間前に Vs <= 0(北風・静穏)だった地点のうち、
     今 Vs >= VS_S(南風)になった地点が SH_MIN 地点以上あること。寒気が強まっただけで、南風側が動いていない場合を除く。
  4. 総観規模の前線(寒冷前線など)は、このルールでは区別していない(今後の課題)。
注意: 風向が欠測(静穏)の地点は Vs が計算できないので、前線ペアに使わない。

使い方: python3 kanto_front_hourly.py <hourly.pkl> <stations.csv> <出力フォルダ> [開始日 終了日]
"""
import sys, csv, math
import numpy as np, pandas as pd

P = dict(DIST_KM=35.0, VS_S=1.0, VS_N=0.0, DT=2.0, EDGES_MIN=3, GAP=1, MIN_HOURS=3, SH_HOURS=3, SH_MIN=0)


def load_stations(path):
    S = {}
    for r in csv.DictReader(open(path, encoding='utf-8-sig')):
        n = r['地点名']; S[n if n != 'つくば' else 'つくば（館野）'] = (float(r['緯度']), float(r['経度']), float(r['標高(m)']))
    return S


def dist_km(a, b):
    dy = (a[0] - b[0]) * 111.2; dx = (a[1] - b[1]) * 111.2 * math.cos(math.radians((a[0] + b[0]) / 2))
    return math.hypot(dx, dy)


def edges_by_hour(A, S, p=P):
    """全時刻の「前線ペア」の本数と、前線ペアに使われた地点数を返す。"""
    names = [n for n in S if n in A]
    idx = A[names[0]].index
    T = pd.DataFrame({n: A[n].temp for n in names}).reindex(idx)
    ws = pd.DataFrame({n: A[n].ws for n in names}).reindex(idx)
    wd = pd.DataFrame({n: A[n].wd for n in names}).reindex(idx)
    Vs = -ws * np.cos(np.radians(wd))
    Vs[ws == 0] = np.nan
    pairs = [(i, j) for i in names for j in names
             if i != j and S[i][0] < S[j][0] and dist_km(S[i], S[j]) <= p['DIST_KM']]
    cnt = pd.Series(0, index=idx); used = {t: set() for t in idx[:0]}
    E = np.zeros((len(idx), len(pairs)), bool)
    for k, (i, j) in enumerate(pairs):
        E[:, k] = ((Vs[i] >= p['VS_S']) & (Vs[j] <= p['VS_N']) & ((T[i] - T[j]) >= p['DT'])).values
    return pd.DataFrame(E, index=idx, columns=[f'{i}|{j}' for i, j in pairs]), pairs


def shift_count(A, S, p=P):
    """各時刻で、SH_HOURS 時間前の Vs が 0 以下(北風・静穏)で、今は Vs >= VS_S(南風)になった地点の数。"""
    names = [n for n in S if n in A]
    idx = A[names[0]].index
    ws = pd.DataFrame({n: A[n].ws for n in names}).reindex(idx)
    wd = pd.DataFrame({n: A[n].wd for n in names}).reindex(idx)
    Vs = -ws * np.cos(np.radians(wd)); Vs[ws == 0] = 0.0     # 静穏は0とみなす(前の時刻の判定用)
    prev = Vs.shift(p['SH_HOURS'])
    return ((prev <= 0) & (Vs >= p['VS_S'])).sum(axis=1)


def events(n_edges, p=P, shift=None):
    """前線ペアの数(と、あれば南風への変化地点数)から事例(開始, 終了, 継続時間, 最大ペア数数)を作る。"""
    ok = (n_edges >= p['EDGES_MIN'])
    if shift is not None and p['SH_MIN'] > 0:
        ok &= (shift >= p['SH_MIN'])
    on = ok.values
    t = n_edges.index; out = []; i = 0; N = len(on)
    while i < N:
        if not on[i]: i += 1; continue
        s = i; e = i; last = i; j = i + 1
        while j < N and j <= last + p['GAP'] + 1:
            if on[j]: last = j
            j += 1
        e = last
        out.append((t[s], t[e], e - s + 1, int(n_edges.iloc[s:e + 1].max())))
        i = e + 1
    return [x for x in out if x[2] >= p['MIN_HOURS']]


if __name__ == '__main__':
    import pickle
    A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); O = sys.argv[3]
    E, pairs = edges_by_hour(A, S)
    n = E.sum(axis=1)
    lo, hi = (sys.argv[4], sys.argv[5]) if len(sys.argv) > 5 else ('2023-12-01', '2023-12-31')
    print('地点', len([k for k in S if k in A]), 'ペア候補の組', len(pairs), P)
    for d in pd.date_range(lo, hi):
        x = n[d:d + pd.Timedelta(hours=23)]
        print(f"{d:%m/%d} 最大ペア数{x.max():>3} ペア>=3の時間{(x>=3).sum():>2}  " + ''.join('█' if v >= 3 else ('▒' if v >= 1 else '・') for v in x.values))
    ev = events(n)
    print('事例(12月のみ)') if lo.startswith('2023-12') else None
    for s, e, h, m in [x for x in ev if lo <= f'{x[0]:%Y-%m-%d}' <= hi]:
        print(f'  {s:%m/%d %H:%M} - {e:%m/%d %H:%M}  {h}時間  最大ペア数{m}')
