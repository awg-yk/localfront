"""延ばした前線ライン(海岸から海岸までの線)が地点を横切った時刻と、藤部 (1992) の条件で「通過」と判定した時刻を比べる。

【線が地点を横切った時刻】
  - 明瞭な前線の259事例(speed_spans.csv、kanto_speed.py と同じ条件: 11〜3月、上位20%・50 km・風の差 2 m/s・上下の風の形・6時間以上)について、
    事例の3時間前から3時間後まで、毎時の延ばした線を求める。
  - 各地点について、一番近い延ばした線までの距離と、線のどちら側(暖かい側か冷たい側か)にいるかを求める。
    線の端より外側にある地点と、線から D_LIM(30 km)より遠い地点は「判定なし」とする。
  - 前の時刻と次の時刻の両方で判定があり、側が変わったら「線が横切った」とする。
    冷たい側 → 暖かい側 = 前線が冷たい側へ進んで地点を通り過ぎた = 気温が上がる通過(+1)。
    暖かい側 → 冷たい側 = 前線が戻った = 気温が下がる通過(−1)。
【比べ方】
  - 藤部の通過(fujibe_passages.csv)のうち、同じ事例の時間帯に起きたものと、同じ地点・同じ向きで、時刻のずれが
    0, ±1, ±2時間以内に対応するかを数える。向きが逆の通過との対応(偶然の目安)も数える。
  - 藤部の地点(標高150 m未満)と、格子法の地点(200 m以下)に共通の地点だけを使う。

使い方: python3 kanto_crossing.py <hourly.pkl> <地点表CSV> <データフォルダ> <図フォルダ>
"""
import sys, pickle
import numpy as np, pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree
from multiprocessing import Pool
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import kanto_grid as K
from kanto_common import load_stations
from kanto_profile_runs import threshold
from kanto_profile_events import is_boso
from kanto_extend import extend
from kanto_speed import resample, L_MIN

D_LIM = 30.0
PAD = 3


def init(a, s, d):
    global A, S, names, xy, mask, THR
    A, S = a, s; names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
    THR = threshold(d)


def sides(t):
    """各地点について (側 +1=暖かい側 / −1=冷たい側 / 0=判定なし, 線までの距離 km)。"""
    T = np.array([A[n].temp.get(t, np.nan) for n in names]); ws = np.array([A[n].ws.get(t, np.nan) for n in names])
    wd = np.array([A[n].wd.get(t, np.nan) for n in names]); Vs = -ws * np.cos(np.radians(wd)); Vs[ws == 0] = 0.0
    Us = -ws * np.sin(np.radians(wd)); Us[ws == 0] = 0.0
    out_s = np.zeros(len(names), int); out_d = np.full(len(names), np.nan)
    if np.isfinite(T).sum() < 30: return out_s, out_d
    F = K.interp(xy, T, mask); G, TFP, nx, ny = K.gradients(F); V = K.interp(xy, Vs, mask); U = K.interp(xy, Us, mask)
    runs = [r for r in K.front_runs(G, TFP, nx, ny, V, THR, L_MIN, U=U) if K.wind_ok(r) and not is_boso(r['xy'])]
    if not runs: return out_s, out_d
    ax = (K.GY[:, 0], K.GX[0])
    NX = RegularGridInterpolator(ax, nx, bounds_error=False, fill_value=np.nan)
    NY = RegularGridInterpolator(ax, ny, bounds_error=False, fill_value=np.nan)
    best = np.full(len(names), np.inf)
    for r in runs:
        q = extend(F, G, r); q = resample(q if q is not None and len(q) >= 2 else r['xy'])
        if len(q) < 3: continue
        n = np.c_[NX(q[:, ::-1]), NY(q[:, ::-1])]
        d, j = cKDTree(q).query(xy)
        for i in range(len(names)):
            if d[i] >= best[i]: continue
            best[i] = d[i]
            interior = 0 < j[i] < len(q) - 1
            if not interior or d[i] > D_LIM or not np.isfinite(n[j[i]]).all(): out_s[i] = 0; out_d[i] = d[i]; continue
            out_s[i] = 1 if np.dot(xy[i] - q[j[i]], n[j[i]]) > 0 else -1; out_d[i] = d[i]
    return out_s, out_d


def event_rows(arg):
    e, a, b = arg
    hrs = pd.date_range(a - pd.Timedelta(hours=PAD), b + pd.Timedelta(hours=PAD), freq='h')
    st = {t: sides(t) for t in hrs}
    rows = []
    for t in hrs:
        s, d = st[t]
        for i, nm in enumerate(names): rows.append((e, t, nm, s[i], d[i]))
    return rows


if __name__ == '__main__':
    A0 = pickle.load(open(sys.argv[1], 'rb')); S0 = load_stations(sys.argv[2]); D, FG = sys.argv[3], sys.argv[4]
    sp = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end'])
    ev = pd.read_csv(f'{D}/speed_events.csv')[['event', 'class']]
    with Pool(4, initializer=init, initargs=(A0, S0, D)) as p:
        R = [x for rows in p.map(event_rows, [(r.event, r.start, r.end) for r in sp.itertuples()]) for x in rows]
    R = pd.DataFrame(R, columns=['event', 't', 'station', 'side', 'dist'])
    R.to_csv(f'{D}/crossing_sides.csv.gz', index=False)

    # 線が地点を横切った時刻
    R = R.sort_values(['event', 'station', 't'])
    prev = R.groupby(['event', 'station']).side.shift(1)
    X = R[(prev.notna()) & (prev != 0) & (R.side != 0) & (prev != R.side)].copy()
    X['sign'] = np.where(R.loc[X.index, 'side'] > 0, 1, -1)       # 冷たい側→暖かい側 = 気温が上がる通過(+1)

    FP = pd.read_csv(f'{D}/fujibe_passages.csv', parse_dates=['t'])
    common = sorted(set(FP.station) & set(R.station))
    X = X[X.station.isin(common)]
    # 藤部の通過のうち、事例の時間帯(前後3時間を含む。最初の時刻は前の時刻がないので除く)に起きたもの
    W = []
    for r in sp.itertuples():
        a, b = r.start - pd.Timedelta(hours=PAD - 1), r.end + pd.Timedelta(hours=PAD)
        f = FP[(FP.t >= a) & (FP.t <= b) & FP.station.isin(common)].copy(); f['event'] = r.event; W.append(f)
    W = pd.concat(W)
    # その時刻に、地点が線から30 km以内だったか(線の近くで起きた藤部の通過か)
    Rk = R.set_index(['event', 't', 'station'])
    W['near'] = [Rk.side.get((e, t, s), 0) != 0 or Rk.side.get((e, t - pd.Timedelta(hours=1), s), 0) != 0
                 for e, t, s in zip(W.event, W.t, W.station)]

    def match(src, dst, tol, same=True):
        key = dst.groupby(['event', 'station', 'sign']).t.apply(lambda s: s.values).to_dict()
        out = []
        for e, s, g, t in zip(src.event, src.station, src.sign, src.t):
            ts = key.get((e, s, g if same else -g))
            if ts is None: out.append(np.nan); continue
            dt = (ts - np.datetime64(t)) / np.timedelta64(1, 'h'); k = np.argmin(np.abs(dt))
            out.append(dt[k] if abs(dt[k]) <= tol else np.nan)
        return np.array(out)

    X['dt_fujibe'] = match(X, W, 3)          # 藤部の時刻 − 線の時刻(時間)
    X['dt_opp'] = match(X, W, 3, same=False)
    W['dt_line'] = match(W, X, 3)
    X = X.merge(ev, on='event'); W = W.merge(ev, on='event')
    X.to_csv(f'{D}/crossing_line.csv', index=False); W.to_csv(f'{D}/crossing_fujibe.csv', index=False)

    def pct(a, tol): return 100 * np.mean(np.abs(a) <= tol) if len(a) else np.nan
    L = ['# 延ばした線が地点を横切った時刻と、藤部の条件の通過の比較', '',
         f'- 事例: 明瞭な前線 {len(sp)} 事例(前後3時間を含む)。共通の地点 {len(common)}。線から {D_LIM:.0f} km 以内・線の端より内側の地点で判定。', '']
    L += ['## 1. 線が横切った時刻に、同じ地点・同じ向きの藤部の通過があるか', '',
          '| | 線が横切った回数 | 同じ時刻 | ±1時間 | ±2時間 | (参考)逆向きの通過 ±1時間 |', '|---|---|---|---|---|---|']
    for lab, m in [('全体', X.sign != 0), ('気温が上がる向き', X.sign > 0), ('気温が下がる向き', X.sign < 0),
                   ('停滞の事例', X['class'] == 'stationary'), ('中間の事例', X['class'] == 'middle'), ('移動の事例', X['class'] == 'moving')]:
        x = X[m]
        L.append(f'| {lab} | {len(x)} | {pct(x.dt_fujibe, 0):.0f}% | {pct(x.dt_fujibe, 1):.0f}% | {pct(x.dt_fujibe, 2):.0f}% | {pct(x.dt_opp, 1):.0f}% |')
    L += ['', '## 2. 藤部の通過の時刻に、同じ地点・同じ向きで線が横切っているか', '',
          '| | 藤部の通過 | 線の近く(30 km以内) | 線が横切った ±1時間 | 線の近くの通過のうち ±1時間 |', '|---|---|---|---|---|']
    for lab, m in [('全体', W.sign != 0), ('気温が上がる通過', W.sign > 0), ('気温が下がる通過', W.sign < 0),
                   ('停滞の事例', W['class'] == 'stationary'), ('中間の事例', W['class'] == 'middle'), ('移動の事例', W['class'] == 'moving')]:
        w = W[m]; wn = w[w.near]
        L.append(f'| {lab} | {len(w)} | {100 * w.near.mean():.0f}% | {pct(w.dt_line, 1):.0f}% | {pct(wn.dt_line, 1):.0f}% |')
    d = X.dt_fujibe.dropna()
    L += ['', f'## 3. 時刻のずれ(藤部の時刻 − 線の時刻、±3時間以内で対応したもの {len(d)} 組)', '',
          '| ずれ | ' + ' | '.join(f'{k:+d}h' for k in range(-3, 4)) + ' |', '|---' * 8 + '|',
          '| 割合 | ' + ' | '.join(f'{100 * np.mean(d == k):.0f}%' for k in range(-3, 4)) + ' |', '',
          f'- ずれの平均 {d.mean():+.2f} 時間(正 = 藤部の通過が線より遅い)']
    st = X.groupby('station').agg(n=('sign', 'size'), hit=('dt_fujibe', lambda a: pct(a, 1))).sort_values('n', ascending=False)
    L += ['', '## 4. 地点別(線が横切った回数の多い地点)', '', '| 地点 | 横切った回数 | ±1時間で藤部の通過あり |', '|---|---|---|']
    L += [f'| {s} | {r.n} | {r.hit:.0f}% |' for s, r in st.head(15).iterrows()]
    open(f'{D}/crossing_summary.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))

    # 図: 左 = 時刻のずれの分布、右 = 事例の分類ごとの対応の割合(±1時間)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    ks = np.arange(-3, 4)
    for sg, col, lab, off in [(1, '#c0392b', 'warming passage (+)', -0.2), (-1, '#2e6fb7', 'cooling passage (−)', 0.2)]:
        dd = X[X.sign == sg].dt_fujibe.dropna(); n = (X.sign == sg).sum()
        axs[0].bar(ks + off, [100 * np.sum(dd == k) / n for k in ks], width=0.38, color=col, label=f'{lab}, n={n}')
    axs[0].set_xlabel('Fujibe passage time − line crossing time (h)'); axs[0].set_ylabel('% of line crossings')
    axs[0].set_title('Time offset at the same station (same sign)', fontsize=10); axs[0].legend(fontsize=8, frameon=False)
    cls = [('stationary', 'Stationary'), ('middle', 'Middle'), ('moving', 'Moving')]
    xs = np.arange(3)
    a1 = [pct(X[X['class'] == c].dt_fujibe, 1) for c, _ in cls]
    a2 = [pct(W[(W['class'] == c) & W.near].dt_line, 1) for c, _ in cls]
    axs[1].bar(xs - 0.2, a1, width=0.38, color='#3a3d42', label='line crossings matched by Fujibe passage')
    axs[1].bar(xs + 0.2, a2, width=0.38, color='#9aa0a6', label='Fujibe passages near line matched by crossing')
    for x, v in zip(xs - 0.2, a1): axs[1].text(x, v + 1, f'{v:.0f}%', ha='center', fontsize=8)
    for x, v in zip(xs + 0.2, a2): axs[1].text(x, v + 1, f'{v:.0f}%', ha='center', fontsize=8)
    axs[1].set_xticks(xs, [l for _, l in cls]); axs[1].set_ylim(0, 100); axs[1].set_ylabel('% within ±1 h')
    axs[1].set_title('Agreement by event class', fontsize=10); axs[1].legend(fontsize=8, frameon=False, loc='upper left')
    for a in axs: a.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); fig.savefig(f'{FG}/4_compare/crossing_vs_fujibe.png', dpi=110)
