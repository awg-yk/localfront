"""時別値(関東の地点)から局地前線の候補事例を、次の4つの簡単な条件で抽出する(試作2)。

【条件】(Vs = 南風成分 = -風速×cos(風向)。南風が正、北風が負、静穏は0)
 ① 地点ごとの通過(各地点・各時刻 t で、1時間値の前後を比べる)
      暖気側: 風が 北風・静穏(Vs <= 0) から 南風(Vs >= +1 m/s) に変わり、かつ気温が +2 ℃ 以上 余分に上がる
      寒気側: 風が 南風(Vs >= +1 m/s) から 北風・静穏(Vs <= 0) に変わり、かつ気温が -3 ℃ 以下 余分に下がる
              (寒気側だけ3 ℃: 午後〜夕方は日変化の降温が大きくばらつき、-2 ℃ では夕方の降温を拾うため。3〜5 ℃ で結果は同じ)
      比べる時刻は t-2(2時間前)と t+1(1時間後)。気温の変化は T(t+1)-T(t-2)。
      「余分に」とは、次の2つを引いた値のこと:
        (a) 同じ月・同じ時刻の平年的な3時間変化(日の出後の昇温などの日変化。全年の中央値)
        (b) その時刻の全地点の中央値(領域全体が一様に暖まる・冷える変化。前線は一部の地点にしか効かない)
 ② 事例へのまとめ: 同じ向き(暖気側どうし・寒気側どうし)の通過を、80 km以内・2時間以内でつなぎ、
      つながった集まりを1事例にする。
 ③ 地点数: 1事例に 8 地点以上の通過があること。
 ④ 気温勾配: 事例の地点付近で、隣り合う地点(8〜35 km)の気温差が、20 kmあたり 7 ℃ 以上になる時刻があること。
 すべて満たした事例を cand=True(局地前線の候補)とする。

【事例の速度・向き】事例の通過時刻を、位置の平面(t = t0 + a*x + b*y)に最小二乗で当てはめて、
  速度(km/h)と、前線が動く向き(北=0°、時計回り)を出す。rms_h は当てはめの残差(時間)。
  総観規模の前線(寒冷前線など)はこの条件では区別できない。

【しきい値の由来】±1 m/s、±2 ℃ は時別値の測定のばらつきより大きい値として置いた。80 km・2時間は、地点間隔約20 kmで
  前線が時速約14 kmで動くとき数地点にわたる範囲。8地点・7 ℃/20 km は2023年12月の目視判断に合わせた暫定値(要検証)。

使い方: python3 kanto_front_stn.py <hourly.pkl> <stations.csv> <出力フォルダ> [開始日 終了日]
"""
import sys, math
import numpy as np, pandas as pd
from kanto_front_hourly import load_stations

P = dict(VS_A=1.0, DTA=2.0, LINK_KM=80.0, LINK_H=2.0, MIN_STN=8, G_MIN=7.0, VS_B=0.0, DTA_COLD=3.0, SPATIAL=1)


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
    for kind, cond in (('warm', (Vb <= -p['VS_B']) & (Va >= p['VS_A']) & (dTa >= p['DTA'])),
                       ('cold', (Vb >= p['VS_A']) & (Va <= -p['VS_B']) & (dTa <= -(p['DTA_COLD'] or p['DTA'])))):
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


def add_gradient(ev, A, S, g_min=None, n_min=None):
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
    g_min = P['G_MIN'] if g_min is None else g_min
    n_min = P['MIN_STN'] if n_min is None else n_min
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
