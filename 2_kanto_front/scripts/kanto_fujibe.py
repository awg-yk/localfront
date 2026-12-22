"""藤部 (1992) の前線の通過の条件 (a)〜(g)(目視の (h) と、事例にまとめる段階は除く)を、時別値に当てはめる。

【流れ込みの条件】(平野の縁の4地点のどれか、その時刻。風向は時計回りの範囲)
  (a) 銚子: 東北東〜南西(67.5〜225°)、5 m/s以上   (b) 館山: 東〜西南西(90〜247.5°)、5 m/s以上
  (c) 前橋: 西南西〜北北東(247.5〜22.5°)、3 m/s以上   (d) 水戸: 北北西〜東南東(337.5〜112.5°)、3 m/s以上
【地点ごとの通過】(標高150 m未満の地点。流れ込みの条件を満たす時刻に、1時間前からの変化を見る)
  (e) 気温の「全地点の平均からの差」が、1時間で1.5 ℃以上変わる(上がる = 暖かい空気の通過、下がる = 冷たい空気の通過)
  (f) 同じ1時間に、風向が90°以上変わる、または風速が3 m/s以上強まる(風向の変化は、前後とも静穏でない時だけ)
  (g) 変化した後の風向が、(a)〜(d)を満たす縁の地点のどれかの風向と45°以内
【期間】 2009/10〜2024/25 の16冬、11〜3月。
【比べ方】
  - 速度の解析の局地前線(259事例)と、以前の条件の事例(上位5%・50 km・風の差2 m/s・6時間、226事例)のそれぞれで、
    事例の期間(前後3時間を含む)に通過のあった地点の数(上昇・下降別)を数える。藤部さんの事例の条件「8地点以上」に届くか。
  - 逆向き: 同じ向きの通過が続く時間のかたまり(1時間の途切れは可)で、通過のあった地点が8地点以上のものを「藤部型の候補」とし、
    格子法の事例と重なるかを見る(藤部さんの (h) と「移動する線として追える」の確認はしていない)。
出力: <data>/fujibe_passages.csv、<data>/fujibe_summary.md
使い方: python3 kanto_fujibe.py <hourly.pkl> <stations.csv> <data>
"""
import sys, pickle
import numpy as np, pandas as pd
from kanto_common import load_stations

INFLOW = [('銚子', 67.5, 225.0, 5.0), ('館山', 90.0, 247.5, 5.0), ('前橋', 247.5, 22.5, 3.0), ('水戸', 337.5, 112.5, 3.0)]
DT, DDIR, DWS, DMATCH, NMIN, PAD = 1.5, 90.0, 3.0, 45.0, 8, 3


def in_range(wd, a, b):
    return ((wd - a) % 360) <= ((b - a) % 360)


def angdiff(a, b):
    return np.abs((a - b + 180) % 360 - 180)


if __name__ == '__main__':
    A = pickle.load(open(sys.argv[1], 'rb')); D = sys.argv[3]
    st = pd.read_csv(sys.argv[2]); st = st[st['標高(m)'] < 150]
    names = [n for n in st['地点名'] if n in A]
    IDX = pd.date_range('2009-11-01 00:00', '2025-03-31 23:00', freq='h'); IDX = IDX[IDX.month.isin([11, 12, 1, 2, 3])]
    T = pd.DataFrame({n: A[n].temp for n in names}).reindex(IDX)
    WS = pd.DataFrame({n: A[n].ws for n in names}).reindex(IDX); WD = pd.DataFrame({n: A[n].wd for n in names}).reindex(IDX)
    dep = T.sub(T.mean(1), axis=0)
    prev = lambda X: X.shift(1, freq='h').reindex(IDX)
    dT = dep - prev(dep)
    calm = (WS == 0) | WS.isna(); pcalm = prev(calm.astype(float)) != 0
    ddir = pd.DataFrame(angdiff(WD.values, prev(WD).values), index=IDX, columns=names).where(~calm & ~pcalm)
    dws = WS - prev(WS)
    # 流れ込み: 満たす縁の地点の風向(なければ NaN)
    inflow_dirs = []
    for n, a, b, v in INFLOW:
        x = A[n].reindex(IDX); ok = (x.ws >= v) & in_range(x.wd, a, b)
        inflow_dirs.append(x.wd.where(ok))
    IF = pd.concat(inflow_dirs, axis=1); IF.columns = [x[0] for x in INFLOW]
    anyin = IF.notna().any(axis=1)
    match = pd.DataFrame(False, index=IDX, columns=names)
    for c in IF.columns:
        d = IF[c]
        match |= pd.DataFrame(angdiff(WD.values, d.values[:, None]) <= DMATCH, index=IDX, columns=names) & d.notna().values[:, None]
    e = dT.abs() >= DT; f = (ddir >= DDIR) | (dws >= DWS); g = match & ~calm
    pas = e & f & g & anyin.values[:, None]
    P = pas.stack(); P = P[P].reset_index(); P.columns = ['t', 'station', 'x']
    P['sign'] = np.sign(dT.stack().reindex(pd.MultiIndex.from_frame(P[['t', 'station']])).values).astype(int)
    P['dT'] = dT.stack().reindex(pd.MultiIndex.from_frame(P[['t', 'station']])).values.round(2)
    P = P.drop(columns='x'); P.to_csv(f'{D}/fujibe_passages.csv', index=False)

    L = ['# 藤部 (1992) の通過の条件 (a)〜(g) を当てはめた結果(11〜3月、2009/10〜2024/25)', '',
         f'地点: 標高150 m未満の {len(names)} 地点。流れ込みの条件(a)〜(d)のどれかを満たす時間: {anyin.mean() * 100:.0f}%({int(anyin.sum())} 時間)。',
         f'通過の数: {len(P)}(暖かい空気の通過 = 気温が上がる {int((P.sign > 0).sum())}、冷たい空気の通過 = 下がる {int((P.sign < 0).sum())})。',
         f'条件ごとに満たす割合(流れ込みのある時間の、地点×時刻): (e) 気温 {e[anyin].stack().mean() * 100:.1f}%、(f) 風 {f[anyin].stack().mean() * 100:.1f}%、'
         f'(g) 風向の一致 {g[anyin].stack().mean() * 100:.1f}%、(e)〜(g) すべて {pas[anyin].stack().mean() * 100:.2f}%。', '']

    def count(a, b):
        x = P[(P.t >= a - pd.Timedelta(f'{PAD}h')) & (P.t <= b + pd.Timedelta(f'{PAD}h'))]
        return x[x.sign > 0].station.nunique(), x[x.sign < 0].station.nunique()

    SP = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end'])
    EVc = pd.read_csv(f'{D}/speed_events.csv').set_index('event')['class']
    BE = pd.read_csv(f'{D}/nm_events_base.csv'); BE['start'] = pd.to_datetime(BE.start + ':00'); BE['end'] = pd.to_datetime(BE.end + ':00')
    for lab, E in ((f'明瞭な前線(速度の解析、{len(SP)}事例)', SP), (f'統計の事例(nm_events_base.csv、{len(BE)}事例)', BE)):
        c = np.array([count(r.start, r.end) for r in E.itertuples()])
        E['n_warm'], E['n_cold'] = c[:, 0], c[:, 1]
        L += [f'## {lab}: 事例の期間(前後3時間を含む)に通過のあった地点の数', '',
              f'- 暖かい空気の通過が1地点以上: {(E.n_warm >= 1).mean() * 100:.0f}%、4地点以上: {(E.n_warm >= 4).mean() * 100:.0f}%、'
              f'**8地点以上: {(E.n_warm >= NMIN).mean() * 100:.0f}%**({int((E.n_warm >= NMIN).sum())} 事例)',
              f'- 冷たい空気の通過が8地点以上: {(E.n_cold >= NMIN).mean() * 100:.0f}%、どちらかが8地点以上: {((E.n_warm >= NMIN) | (E.n_cold >= NMIN)).mean() * 100:.0f}%',
              f'- 暖かい空気の通過の地点数: 中央値 {E.n_warm.median():.0f}、最大 {E.n_warm.max()}', '']
        if 'event' in E:
            E['class'] = E.event.map(EVc).fillna('none')
            L += ['分類ごとの「暖かい空気の通過が8地点以上」の割合: ' + '、'.join(
                f"{ {'stationary': '停滞', 'middle': '中間', 'moving': '移動', 'none': '分類外'}[k]} {(g_.n_warm >= NMIN).mean() * 100:.0f}%({len(g_)}事例)"
                for k, g_ in E.groupby('class')), '']
            E[['event', 'start', 'end', 'n_warm', 'n_cold', 'class']].to_csv(f'{D}/fujibe_vs_speed_events.csv', index=False)

    # 藤部型の候補: 同じ向きの通過が続く時間のかたまり
    C = []
    for s in (1, -1):
        hrs = pd.Series(1, index=sorted(P[P.sign == s].t.unique()))
        if not len(hrs): continue
        grp = (hrs.index.to_series().diff() > pd.Timedelta('2h')).cumsum()
        for _, h in hrs.groupby(grp.values):
            a, b = h.index.min(), h.index.max(); x = P[(P.sign == s) & (P.t >= a) & (P.t <= b)]
            if x.station.nunique() >= NMIN:
                ov_s = ((SP.start - pd.Timedelta(f'{PAD}h') <= b) & (SP.end + pd.Timedelta(f'{PAD}h') >= a)).any()
                ov_b = ((BE.start - pd.Timedelta(f'{PAD}h') <= b) & (BE.end + pd.Timedelta(f'{PAD}h') >= a)).any()
                C.append(dict(sign=s, start=a, end=b, n_stn=x.station.nunique(), n_pass=len(x), month=a.month, start_hour=a.hour,
                              grid_distinct=int(ov_s), grid_base=int(ov_b)))
    C = pd.DataFrame(C).sort_values('start'); C.to_csv(f'{D}/fujibe_candidates.csv', index=False)
    w = C[C.sign > 0]; c_ = C[C.sign < 0]
    L += ['## 藤部型の候補(同じ向きの通過が8地点以上。目視の確認と「移動する線」の確認はしていない)', '',
          f'- 暖かい空気の通過: {len(w)} 候補(1冬あたり {len(w) / 16:.1f})。うち格子法の統計の事例と重なる {w.grid_base.mean() * 100:.0f}%、'
          f'明瞭な前線と重なる {w.grid_distinct.mean() * 100:.0f}%',
          f'- 冷たい空気の通過: {len(c_)} 候補(1冬あたり {len(c_) / 16:.1f})。うち格子法の統計の事例と重なる {c_.grid_base.mean() * 100:.0f}%',
          f'- 藤部 (1992) は11年で暖かい空気の通過190事例(1年あたり約17、通年)、冷たい空気の通過177事例。', '',
          '暖かい空気の通過の候補の月別: ' + '、'.join(f'{m}月 {n}' for m, n in w.month.value_counts().reindex([11, 12, 1, 2, 3]).fillna(0).astype(int).items()),
          '暖かい空気の通過の候補の開始時刻(6時間ごと): ' + '、'.join(f'{h}〜{h + 5}時 {n}' for h, n in (w.start_hour // 6 * 6).value_counts().reindex([0, 6, 12, 18]).fillna(0).astype(int).items()), '']
    y = C[(C.start >= '2023-11-01') & (C.start < '2024-04-01')]
    L += ['## 2023/24冬の候補(確認用)', '', '| 向き | 期間 | 地点数 | 格子法(統計)と重なる | 明瞭な前線と重なる |', '|---|---|---|---|---|']
    L += [f"| {'上昇' if r.sign > 0 else '下降'} | {r.start:%m-%d %H}〜{r.end:%m-%d %H}時 | {r.n_stn} | {'○' if r.grid_base else ''} | {'○' if r.grid_distinct else ''} |" for r in y.itertuples()]
    open(f'{D}/fujibe_summary.md', 'w').write('\n'.join(L)); print('\n'.join(L))
