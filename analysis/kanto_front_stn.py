"""時別値(関東の地点)から、地点ごとの「前線の通過」を検出し、近くの地点で時間順に並ぶかを確かめて事例にする(試作2)。

kanto_front_hourly.py(隣り合う2地点の差を数える方式)との違い: 前線が「動いて地点を通過する」ことを使う。

手順
 1. 地点ごとの通過の検出(各地点・各時刻 t について)
      風    : Vs = -風速*cos(風向)(南風が正)。静穏(風速0)は Vs=0。風向が欠測で風速が0より大きいときは判定しない。
      気温変化: dT = T(t+1) - T(t-2)(3時間の変化)から、「同じ月・同じ時刻の平年的な3時間変化(全年の中央値)」を引いた値 dTa。
               → 日の出後の昇温・夕方の降温を前線と間違えないため。
      暖気側の通過 'warm': Vs(t-2) <= 0 かつ Vs(t+1) >= VS_A かつ dTa >= DTA
      寒気側の通過 'cold': Vs(t-2) >= 0 かつ Vs(t+1) <= -VS_A かつ dTa <= -DTA
      SPATIAL=1 のときは、さらに「その時刻の全地点の dTa の中央値」を引く(領域全体が一様に暖まる・冷える変化を除く。前線は一部の地点だけに効く)。
      同じ地点で通過が連続するときは、|dTa| が最大の時刻を通過時刻とする(3時間以内の重複を除く)。
 2. 事例への束ね: 同じ種類の通過を、距離 LINK_KM 以内・時刻差 LINK_H 時間以内でつなぎ、つながった地点の集まりを1事例にする。
      異なる地点が MIN_STN 以上あることを求める。
 3. 平面波の当てはめ: 事例の通過時刻 t_k を、地点の位置(北東方向の km: x, y)で t = t0 + a*x + b*y に最小二乗で当てはめる。
      速度 v = 1/sqrt(a^2+b^2) [km/h]、動く向き = (a, b) の向き(北=0°、時計回り)。残差(時間)のRMSも出す。
      事例の地点が一直線に並ぶ場合など、当てはめが不安定なものは速度を出さない。

使い方: python3 kanto_front_stn.py <hourly.pkl> <stations.csv> <出力フォルダ> [開始日 終了日]
"""
import sys, math
import numpy as np, pandas as pd
from kanto_front_hourly import load_stations

P = dict(VS_A=1.0, DTA=2.0, LINK_KM=80.0, LINK_H=2.0, MIN_STN=4, SPATIAL=1)


def station_passages(A, S, lo=None, hi=None, p=P):
    """全地点の通過のリスト(DataFrame: stn, t, kind, dTa, Vs_b, Vs_a)。lo..hi は結果を出す期間(平年値は全期間で作る)。"""
    names = [n for n in S if n in A]
    idx = A[names[0]].index
    T = pd.DataFrame({n: A[n].temp for n in names}).reindex(idx)
    ws = pd.DataFrame({n: A[n].ws for n in names}).reindex(idx)
    wd = pd.DataFrame({n: A[n].wd for n in names}).reindex(idx)
    Vs = -ws * np.cos(np.radians(wd))
    Vs[ws == 0] = 0.0
    dT = T.shift(-1) - T.shift(2)                              # T(t+1) - T(t-2)
    key = [idx.month, idx.hour]
    clim = dT.groupby(key).transform('median')                 # 同じ月・同じ時刻の3時間変化の中央値
    dTa = dT - clim
    if p.get('SPATIAL'):                       # 領域全体の昇温・降温(日射・海陸風など)を、各時刻の全地点の中央値として引く
        dTa = dTa.sub(dTa.median(axis=1), axis=0)
    Vb = Vs.shift(2); Va = Vs.shift(-1)
    rows = []
    for kind, cond in (('warm', (Vb <= 0) & (Va >= p['VS_A']) & (dTa >= p['DTA'])),
                       ('cold', (Vb >= 0) & (Va <= -p['VS_A']) & (dTa <= -p['DTA']))):
        if lo is not None:
            cond = cond.loc[lo:hi]
        for n in names:
            c = cond[n]
            ts = c.index[c.values]
            last = None
            run = []
            for t in list(ts) + [None]:
                if t is not None and run and (t - run[-1]) <= pd.Timedelta(hours=3):
                    run.append(t); continue
                if run:                                         # 連続した通過のうち |dTa| 最大の時刻を採用
                    best = max(run, key=lambda u: abs(dTa.at[u, n]))
                    rows.append((n, best, kind, float(dTa.at[best, n]), float(Vb.at[best, n]), float(Va.at[best, n])))
                run = [t] if t is not None else []
    return pd.DataFrame(rows, columns=['stn', 't', 'kind', 'dTa', 'Vs_b', 'Vs_a'])


def _xy(S, n, lat0, lon0):
    la, lo, _ = S[n]
    return (lo - lon0) * 111.2 * math.cos(math.radians(lat0)), (la - lat0) * 111.2


def build_events(pas, S, p=P):
    """通過を事例に束ね、平面波を当てはめる。"""
    out = []
    for kind, g in pas.groupby('kind'):
        g = g.sort_values('t').reset_index(drop=True)
        n = len(g); parent = list(range(n))
        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]; i = parent[i]
            return i
        xy = [_xy(S, s, 36.0, 140.0) for s in g.stn]
        tt = g.t.values.astype('datetime64[m]').astype(float) / 60.0      # 時間
        for i in range(n):
            for j in range(i + 1, n):
                if tt[j] - tt[i] > p['LINK_H']: break
                if g.stn[i] != g.stn[j] and math.hypot(xy[i][0] - xy[j][0], xy[i][1] - xy[j][1]) <= p['LINK_KM']:
                    parent[find(i)] = find(j)
        comp = {}
        for i in range(n): comp.setdefault(find(i), []).append(i)
        for ids in comp.values():
            # 同じ地点が複数あるときは、通過時刻の中央に近いものだけ残す(1地点1点)
            sub = g.loc[ids]
            sub = sub.loc[sub.groupby('stn')['dTa'].apply(lambda s: s.abs().idxmax())]
            if len(sub) < p['MIN_STN']: continue
            X = np.array([_xy(S, s, 36.0, 140.0) for s in sub.stn])
            t = sub.t.values.astype('datetime64[m]').astype(float) / 60.0
            t0m = t.mean()
            A_ = np.c_[np.ones(len(sub)), X[:, 0], X[:, 1]]
            ok = np.linalg.matrix_rank(A_ - np.r_[[[0, X[:, 0].mean(), X[:, 1].mean()]]] * 0 ) == 3
            v = az = rms = np.nan
            if ok and np.ptp(X[:, 0]) + np.ptp(X[:, 1]) > 20:
                coef, *_ = np.linalg.lstsq(A_, t - t0m, rcond=None)
                a, b = coef[1], coef[2]; r = (t - t0m) - A_ @ coef
                rms = float(np.sqrt((r ** 2).mean()))
                if math.hypot(a, b) > 1e-9:
                    v = 1.0 / math.hypot(a, b); az = (math.degrees(math.atan2(a, b))) % 360   # 動く向き(北=0、時計回り)
            out.append(dict(kind=kind, t_start=sub.t.min(), t_end=sub.t.max(), n_stn=len(sub),
                            lat=np.mean([S[s][0] for s in sub.stn]), speed_kmh=v, dir_deg=az, rms_h=rms,
                            dTa_med=float(sub.dTa.median()), stations=' '.join(sub.sort_values('t').stn)))
    return pd.DataFrame(out).sort_values('t_start').reset_index(drop=True) if out else pd.DataFrame()


def add_gradient(ev, A, S, g_min=7.0, n_min=8):
    """事例ごとに、事例の地点付近の「隣接地点間の気温勾配(℃/20 km)」の期間内最大値 grad_max を付ける。
    隣接 = 距離 8〜35 km の2地点で、少なくとも一方が事例の地点。期間は事例の開始1時間前〜終了1時間後。
    目視で「温度勾配がはっきりした」事例を分けるための指標(気温の値そのものの空間差を見る)。
    cand = (地点数 >= n_min) かつ (grad_max >= g_min)。しきい値は2023年12月の目視判断に合わせた暫定値(要検証)。"""
    names = [n for n in S if n in A]
    T = pd.DataFrame({n: A[n].temp for n in names})
    def d(a, b):
        return math.hypot((S[a][1] - S[b][1]) * 111.2 * math.cos(math.radians(36)), (S[a][0] - S[b][0]) * 111.2)
    pairs = [(a, b, d(a, b)) for i, a in enumerate(names) for b in names[i + 1:] if 8 <= d(a, b) <= 35]
    gm = []
    for r in ev.itertuples():
        st = set(r.stations.split()); t0 = r.t_start - pd.Timedelta('1h'); t1 = r.t_end + pd.Timedelta('1h')
        g = [((T.loc[t0:t1, a] - T.loc[t0:t1, b]).abs() / dd * 20).max() for a, b, dd in pairs if a in st or b in st]
        gm.append(float(np.nanmax(g)) if g else np.nan)
    ev = ev.copy(); ev['grad_max'] = gm
    ev['cand'] = (ev.n_stn >= n_min) & (ev.grad_max >= g_min)
    return ev


if __name__ == '__main__':
    import pickle
    A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); O = sys.argv[3]
    lo, hi = (sys.argv[4], sys.argv[5]) if len(sys.argv) > 5 else ('2023-12-01', '2023-12-31 23:00')
    pas = station_passages(A, S, lo, hi)
    ev = add_gradient(build_events(pas, S), A, S)
    pd.options.display.width = 250; pd.options.display.max_colwidth = 80
    print('地点の通過', len(pas), '事例', len(ev), P)
    print(ev.drop(columns='stations').assign(t_start=ev.t_start.dt.strftime('%m/%d %H'), t_end=ev.t_end.dt.strftime('%m/%d %H')).round(1).to_string())
    ev.to_csv(f'{O}/front_stn_events_{lo[:7]}.csv', index=False)
