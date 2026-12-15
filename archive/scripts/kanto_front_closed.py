"""境界ペアのある時刻に、気温の等値線(境界ペアの気温の平均値の等値線)を描き、閉じているか開いているかを調べる(試作)。

考え方(ユーザーの見方): 局地前線をラインで引いたとき、**ラインが閉じていなければ前線とみなす**。
  1. 各時刻の気温(全地点)を、三角形分割で線形補間する(matplotlib.tri)。観測点の凸包の外は補間しない。
  2. 境界ペアの気温の平均 (T_南 + T_北)/2 の中央値を、等値線の高さにする。
  3. その高さの等値線のうち、境界ペアの中点から 25 km 以内を通るものを「前線のライン」とする。
  4. ラインが閉じた輪(始点=終点)なら「閉じている」(局地的な暖かい領域・冷たい領域の輪郭)、
     開いていれば(観測領域の端から端まで通っていれば)「開いている」とする。
  5. 長さ LEN_MIN(60 km)以上の「開いている」ラインがあれば、その時刻は「開いた前線」とする。
使い方: python3 kanto_front_closed.py <hourly.pkl> <stations.csv> <events csvのフォルダ> <図の出力フォルダ>
"""
import sys, glob, math
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.tri as mtri
from kanto_front_hourly import load_stations
import kanto_front_hourly as H

LEN_MIN = 60.0; NEAR_KM = 25.0
KX = 111.2 * math.cos(math.radians(36)); KY = 111.2


def analyse(A, S, ts, E, pairs, T_all):
    """ts の各時刻について、開いたラインの有無を返す DataFrame。"""
    rows = []
    for t in ts:
        act = E.loc[t].values
        if act.sum() < 3:
            rows.append((t, int(act.sum()), np.nan, 0, 0, 0.0)); continue
        names = list(T_all.columns)
        Tt = T_all.loc[t].dropna()
        xs = np.array([S[n][1] * KX for n in Tt.index]); ys = np.array([S[n][0] * KY for n in Tt.index])
        tri = mtri.Triangulation(xs, ys)
        # 細長い三角形(凸包の外の補間)を除く
        mask = mtri.TriAnalyzer(tri).get_flat_tri_mask(0.05)
        tri.set_mask(mask)
        P = [pairs[k] for k in np.where(act)[0]]
        mids = np.array([((S[i][1] + S[j][1]) / 2 * KX, (S[i][0] + S[j][0]) / 2 * KY) for i, j in P])
        lev = float(np.median([(T_all.loc[t, i] + T_all.loc[t, j]) / 2 for i, j in P]))
        fig = plt.figure(); ax = fig.add_subplot(111)           # 等値線を取り出すための一時的な図
        cs = ax.tricontour(tri, Tt.values, levels=[lev])
        segs = cs.allsegs[0]
        plt.close(fig)
        n_open = n_closed = 0; best_len = 0.0
        for v in segs:
            v = np.asarray(v)
            if len(v) < 2: continue
            closed = bool(np.allclose(v[0], v[-1]))
            length = float(np.sum(np.hypot(*np.diff(v, axis=0).T)))
            near = np.min(np.hypot(v[:, None, 0] - mids[None, :, 0], v[:, None, 1] - mids[None, :, 1])) <= NEAR_KM
            if not near: continue
            if closed: n_closed += 1
            elif length >= LEN_MIN: n_open += 1; best_len = max(best_len, length)
        rows.append((t, int(act.sum()), lev, n_open, n_closed, best_len))
    return pd.DataFrame(rows, columns=['t', 'pairs', 'level', 'open_lines', 'closed_lines', 'open_len_km']).set_index('t')


if __name__ == '__main__':
    import pickle
    A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2])
    A = {k: v.loc['2023-11-28':'2024-03-02'] for k, v in A.items()}
    q = dict(H.P); q['DT'] = 3.0
    E, pairs = H.edges_by_hour(A, S, q)
    names = [n for n in S if n in A]
    T_all = pd.DataFrame({n: A[n].temp for n in names})
    ev = pd.concat([pd.read_csv(f, parse_dates=['t_start', 't_end']) for f in sorted(glob.glob(f'{sys.argv[3]}/front_stn_events_*.csv'))]); ev = ev[ev.cand]
    rows = []
    for r in ev.itertuples():
        ts = pd.date_range(r.t_start - pd.Timedelta('3h'), r.t_end + pd.Timedelta('3h'), freq='h')
        ts = [t for t in ts if t in E.index]
        res = analyse(A, S, ts, E, pairs, T_all)
        use = res[res.pairs >= 3]
        rows.append(dict(event=f'{r.t_start:%m/%d %H}', hours_pairs3=len(use), hours_open=int((use.open_lines > 0).sum()),
                         hours_closed_only=int(((use.open_lines == 0) & (use.closed_lines > 0)).sum()), max_open_km=float(use.open_len_km.max()) if len(use) else np.nan))
    R = pd.DataFrame(rows)
    pd.options.display.width = 200
    print(R.round(0).to_string(index=False))
    R.to_csv(f'{sys.argv[3]}/front_closed_summary.csv', index=False)
