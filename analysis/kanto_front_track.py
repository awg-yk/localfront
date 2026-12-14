"""候補事例について、1時間ごとの「前線の南北位置」を求め、前線が動いていた時間と停滞していた時間を数える(試作)。
現在使っているのは track_edges(隣り合う2地点の組から位置を求める方式)。track_split(全地点を緯度で南北に分ける方式)は、領域の端に張り付くため使わない。

考え方(ユーザーの見方に合わせた): 前線 = 「南側に暖気(南風)、北側に寒気(北風・静穏)」の境界。
  1. 各時刻、全地点を南北(緯度)に並べ、境界の緯度 phi を仮に置く。phi より南の地点が南風(Vs >= +1 m/s)、
     北の地点が北風・静穏(Vs <= 0)であるほど「一致」とする。一致の割合が最大になる phi を、その時刻の前線位置とする。
     (風が欠測の地点は使わない。Vs = -風速*cos(風向)、静穏は0)
  2. その時刻に前線が「ある」とするのは、次をすべて満たすとき:
       - 一致の割合 >= AGREE(0.65。冬の風は南北にきれいに分かれないので、0.8だとほとんど存在しないと判定される)
       - 境界の南北それぞれに 5 地点以上
       - 南側の平均気温 - 北側の平均気温 >= DT_EDGE(3 ℃)(南が暖かい)
  3. 前線がある時間の中で、3時間の位置変化 |phi(t+1) - phi(t-2)| が STAY_KMH(5 km/h) 以下なら「停滞」、超えれば「移動」。
     (位置は 1度 = 111.2 km。km/h = 位置変化[km] / 3 時間)
注意: 前線が東西に伸びて南北に動くことを前提にした位置(緯度だけ)。東西で位置が違う前線は平均的な位置になる。

使い方: python3 kanto_front_track.py <hourly.pkl> <stations.csv> <events csv を含むフォルダ(out/data)> <図の出力フォルダ>
"""
import sys, glob
import numpy as np, pandas as pd
from kanto_front_hourly import load_stations

P = dict(AGREE=0.65, MIN_SIDE=5, DT_EDGE=3.0, EDGES_MIN=5, STAY_KMH=5.0, PAD_H=6)


def track_split(A, S, t0, t1, p=P):
    """t0..t1 の各時刻の前線位置(緯度)と存在判定を返す DataFrame(index=時刻)。"""
    names = [n for n in S if n in A]
    lat = pd.Series({n: S[n][0] for n in names})
    idx = A[names[0]].index
    sel = (idx >= t0) & (idx <= t1)
    ws = pd.DataFrame({n: A[n].ws for n in names}).loc[sel]
    wd = pd.DataFrame({n: A[n].wd for n in names}).loc[sel]
    T = pd.DataFrame({n: A[n].temp for n in names}).loc[sel]
    Vs = -ws * np.cos(np.radians(wd)); Vs[ws == 0] = 0.0
    rows = []
    for t in Vs.index:
        v = Vs.loc[t].dropna(); tt = T.loc[t]
        v = v[tt.reindex(v.index).notna()]
        if len(v) < 2 * p['MIN_SIDE']:
            rows.append((t, np.nan, np.nan, np.nan, False)); continue
        order = v.index[np.argsort(lat[v.index].values)]
        vv = v.loc[order].values; la = lat[order].values
        south = vv >= 1.0; north = vv <= 0.0
        n = len(vv); best = (-1, None, 0)
        for k in range(p['MIN_SIDE'], n - p['MIN_SIDE'] + 1):       # 南から k 地点目までを南側とする
            agree = (south[:k].sum() + north[k:].sum()) / n
            if agree > best[0]: best = (agree, k, 0)
        agree, k, _ = best
        phi = (la[k - 1] + la[k]) / 2
        dT = tt.loc[order[:k]].mean() - tt.loc[order[k:]].mean()
        ok = (agree >= p['AGREE']) and (dT >= p['DT_EDGE'])
        rows.append((t, phi, agree, dT, bool(ok)))
    return pd.DataFrame(rows, columns=['t', 'phi', 'agree', 'dT', 'exists']).set_index('t')


def track_edges(A, S, t0, t1, p=P, E_cache={}):
    """隣り合う2地点の組(kanto_front_hourly.edges_by_hour の『前線ペア』)から、前線の位置と存在を決める。
    前線ペア = 南側が南風(Vs>=+1)・北側が北風寄り(Vs<=0)・南側が DT_EDGE ℃以上暖かい、距離35 km以内の組。
    存在: 前線ペアが EDGES_MIN 組以上ある時刻。 位置: その時刻の前線ペアの中点の緯度の中央値。"""
    import kanto_front_hourly as H
    key = id(A)
    if key not in E_cache:
        q = dict(H.P); q['DT'] = p['DT_EDGE']
        E, pairs = H.edges_by_hour(A, S, q)
        mid = np.array([(S[i][0] + S[j][0]) / 2 for i, j in pairs])
        E_cache[key] = (E, mid)
    E, mid = E_cache[key]
    sub = E.loc[t0:t1]
    n = sub.sum(axis=1)
    phi = pd.Series([np.median(mid[row]) if row.any() else np.nan for row in sub.values], index=sub.index)
    return pd.DataFrame({'phi': phi, 'agree': n, 'dT': np.nan, 'exists': n >= p['EDGES_MIN']})


def summarize(tr, p=P):
    """存在時間・移動時間・停滞時間(時間)と、位置変化から速度を返す。"""
    phi = tr.phi.where(tr.exists)
    sp = (phi.shift(-1) - phi.shift(2)) * 111.2 / 3          # km/h(北向きが正)。t-2 から t+1 の3時間
    ex = tr.exists
    moving = ex & (sp.abs() > p['STAY_KMH'])
    stay = ex & (sp.abs() <= p['STAY_KMH'])
    return dict(exists_h=int(ex.sum()), moving_h=int(moving.sum()), stay_h=int(stay.sum()),
                phi_min=float(phi.min()) if ex.any() else np.nan, phi_max=float(phi.max()) if ex.any() else np.nan), sp


if __name__ == '__main__':
    import pickle
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); D = sys.argv[3]; F = sys.argv[4]
    evs = pd.concat([pd.read_csv(f, parse_dates=['t_start', 't_end']) for f in sorted(glob.glob(f'{D}/front_stn_events_*.csv'))])
    evs = evs[evs.cand].sort_values('t_start')
    rows = []; keep = []
    for r in evs.itertuples():
        t0 = r.t_start - pd.Timedelta(hours=P['PAD_H']); t1 = r.t_end + pd.Timedelta(hours=P['PAD_H'])
        tr = track_edges(A, S, t0, t1); s, sp = summarize(tr)
        rows.append(dict(event=f'{r.t_start:%Y-%m-%d %H}', kind=r.kind, passage_h=int((r.t_end - r.t_start).total_seconds() / 3600) + 1, **s))
        keep.append((r, tr, sp))
    R = pd.DataFrame(rows)
    pd.options.display.width = 200
    print(R.round(2).to_string(index=False))
    R.to_csv(f'{D}/front_track_summary.csv', index=False)
    n = len(keep); cols = 4; nr = (n + cols - 1) // cols
    fig, axs = plt.subplots(nr, cols, figsize=(4.2 * cols, 3 * nr), squeeze=False)
    for ax in axs.ravel(): ax.axis('off')
    for ax, (r, tr, sp) in zip(axs.ravel(), keep):
        ax.axis('on')
        ph = tr.phi.where(tr.exists)
        ax.plot(tr.index, tr.phi, color='lightgray', lw=1)      # 前線ペアが1組以上ある時刻の位置(灰)
        ax.plot(tr.index, ph, color='tab:red', lw=2)
        ax.axvspan(r.t_start, r.t_end, color='tab:blue', alpha=0.12)
        ax.set_title(f'{r.t_start:%Y-%m-%d %H}h ({"warm" if r.kind=="warm" else "cold"}, {r.n_stn} stn)', fontsize=9)
        ax.set_ylim(34.9, 37.2); ax.tick_params(labelsize=7)
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%d/%H')); ax.set_ylabel('front latitude (N)', fontsize=7)
    fig.suptitle('Hourly front latitude from neighbouring-station pairs (red = >=5 pairs, gray = 1-4 pairs; blue band = passage period)', fontsize=10)
    fig.tight_layout(); fig.savefig(f'{F}/front_track.png', dpi=90)
