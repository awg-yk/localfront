"""上下の風の形と、緩めた温度傾度で、局地前線の候補の事例を作る(2026-12-22 ユーザーが採用)。
時刻ごとの条件(すべて): 温度傾度 上位20%以上・50 km以上・風の差(南風成分か東風成分)2 m/s以上の線がある / ①勝浦の上空600〜1500 m の平均の南風 ≥ 2 m/s(2026-12-22 に「どこかで ≥ 3 m/s」から変更)。ただし、銚子の東風成分が 3 m/s 以上の時刻は問わない(CAD では勝浦も寒気に入るため。2026-12-23)
  ②熊谷の地上に海からの風がない(南風成分も東風成分も < 1 m/s) / ③熊谷の上空900〜2700 m のどこかで南風 ≥ 1 m/s。上空の観測がない時刻は、①③のうち観測がない方を問わない。
  房総だけの線は使わない: 線の半分より多くが房総(35.55°N より南、139.8°E より東)にある線は除く(上総丘陵の坂畑などの冷え込みで出る線のため)。
事例: 条件を満たす時刻が6時間以上続く(1時間の途切れは可)。さらに、上空300〜3000 m の10層のうち観測が抜けている割合(勝浦と熊谷の平均)が、事例の平均で40%以下。
  暖気側の海岸の風(2026-12-23 ユーザーの提案): 事例の半分以上の時刻で、南の型(館山か勝浦の風速が 3 m/s 以上で、南風成分 ≥ 0)か東の型(銚子の東風成分 ≥ 3 m/s)を満たす。
  冷気層の型分け(2026-12-23 ユーザーの提案): 熊谷の寒気の層(下から続く北風の層)が600 m 以上ある時刻が半分以上の事例を、1 CAD型 / 2 総観規模の前線型 / 3 冬型など に分け、2 だけを外す(cold_types)。
  抜け = 空気が乾いているなどで風を測れない高さ。前後12時間に1つも観測がなければ装置の停止とみなし、抜けに数えない。
除く期間: 2014-01-10 10時〜03-27 16時(熊谷と勝浦の両方の上空の観測がない。ユーザー判断 2026-12-22)。
出力: <data>/profile_events.csv(old = 重なる今の226事例の番号、new = 重なりなし、cad = 論文の方法の CAD と重なる、nokat/nokum = 上空の観測がない時刻の割合。番号 no は、最初に採用したときの271事例の番号 event_numbers.csv を期間の重なりで引き継ぐ。どれにも重ならない、または2つに分かれた事例の短い方は新しい番号)
使い方: python3 kanto_profile_events.py <data>"""
import sys
import numpy as np, pandas as pd
import kanto_grid as K
from kanto_profile_runs import flags, SEA_E
from kanto_profile_eval import truth, hit, events
PCT, L_MIN, DUR, MISS_MAX = 20, 50, 6, .4
COLD_H, COLD_SHARE, TURN = 600, .5, 30   # 熊谷の寒気の層が厚い事例の型分け(cold_types)。総観規模の前線型だけを外す
SEA_SHARE = .5   # 暖気側の海岸の風を満たす時刻の割合
GAP = (pd.Timestamp('2014-01-10 10:00'), pd.Timestamp('2014-03-27 16:00'))


def shape_ok(f):
    """上下の風の形①②③を満たす時刻(観測がない方は問わない。銚子に東風がある時刻は①を問わない)"""
    ge = lambda s, a: (s >= a) | s.isna(); return (ge(f.katm, 2) | (f.sea_e >= SEA_E)) & ge(f.kum, 1) & ~(f.sfc >= 1) & ~(f.sfcu <= -1)


def sea_wind(f, E):
    """暖気側の海岸の風(南の型か東の型)を満たす時刻の割合"""
    s = f.sea_s | (f.sea_e >= SEA_E); return np.array([s[a:b].mean() for a, b in zip(E.start, E.end)])


def cold_types(D, f, E):
    """熊谷の寒気の層が厚い事例(COLD_H m 以上の時刻が COLD_SHARE 以上。観測がない時刻は数えない)を分ける。
    1 = CAD型(前線の両側の地上風の差が、南北より東西で大きい) / 2 = 総観規模の前線型(300〜3000 m の風向が反時計回りに TURN° 以上) / 3 = 冬型など(どちらでもない) / 0 = 厚くない
    戻り値: 型、厚い時刻の割合、風向の回り(°、時計回りが正)、風の差の南風成分 dv と東風成分 de(毎時の一番長い線の、事例の中央値)"""
    g = (f.dep >= COLD_H).astype(float).where(f.dep.notna()); q = pd.read_csv(f'{D}/profile_runs.csv.gz', parse_dates=['t']).iloc[front_lines(D)[3]].sort_values('len').groupby('t')[['dv', 'de']].last().reindex(f.index); o = []
    for a, b in zip(E.start, E.end):
        sh, tn, dv, de = g[a:b].mean(), f.turn[a:b].mean(), q.dv[a:b].median(), q.de[a:b].median(); o.append((0 if not sh >= COLD_SHARE else 1 if de > dv else 2 if tn <= -TURN else 3, round(sh, 2), round(tn), round(dv, 1), round(de, 1)))
    return pd.DataFrame(o, columns=['ctype', 'cold_share', 'turn', 'dv', 'de'], index=E.index)


def numbers(D, E):
    """event_numbers.csv の番号を、期間の重なりが一番長い事例に引き継ぐ"""
    N = pd.read_csv(f'{D}/event_numbers.csv', parse_dates=['start', 'end']); q = sorted(((min(e.end, n.end) - max(e.start, n.start), e.Index, n.no) for e in E.itertuples() for n in N.itertuples() if e.start <= n.end and e.end >= n.start), key=lambda x: (-x[0], x[1])); o = {}
    for _, i, no in q:
        if i not in o and no not in o.values(): o[i] = no
    x = max(N.no)
    for i in E.index:
        if i not in o: x += 1; o[i] = x; print('新しい番号', x, E.start[i])
    return [o[i] for i in E.index]


def in_boso(la, lo): return (la < 35.55) & (lo > 139.8)


def is_boso(xy): return in_boso(xy[:, 1] / K.KY + 36, xy[:, 0] / K.KX + 140).mean() > .5


def missing(D): return missing_of(pd.read_csv(f'{D}/profile_hourly.csv.gz', index_col=0, parse_dates=True))


def missing_of(P):
    o = {}
    for k in ('kat', 'kum'): ok = P[[f'{k}_v{z}' for z in range(300, 3001, 300)]].notna(); o[k] = (1 - ok.mean(axis=1)).where(ok.any(axis=1).rolling(25, center=True, min_periods=1).max() > 0)
    return pd.DataFrame(o).mean(axis=1)


def boso_share(D):
    z = np.load(f'{D}/profile_runs_cells.npz'); i = np.repeat(np.arange(len(z['n'])), z['n']); iy, ix = np.divmod(z['cells'], K.GX.shape[1]); inb = in_boso(K.LAT[iy], K.LON[ix]); return np.bincount(i, inb, len(z['n'])) / z['n']


def front_lines(D):
    """採用した条件(上下の風の形を除く)の線。戻り値 t = 線の時刻(ns)、off・cells = 線 q の格子の番号は cells[off[q]:off[q + 1]]、sel = 条件を満たす線の番号"""
    R = pd.read_csv(f'{D}/profile_runs.csv.gz', parse_dates=['t']); z = np.load(f'{D}/profile_runs_cells.npz'); off = np.r_[0, np.cumsum(z['n'])]
    sel = np.flatnonzero(((R.pct == PCT) & (R.len >= L_MIN) & ((R.dv >= K.WIND_MIN) | (R.de >= K.WIND_MIN)) & (boso_share(D) <= .5)).values); return R.t.values.astype('datetime64[ns]').astype(np.int64)[sel], off, z['cells'], sel


if __name__ == '__main__':
    D = sys.argv[1]; f = flags(D); T = truth(D); R = pd.read_csv(f'{D}/profile_runs.csv.gz', parse_dates=['t']); R['boso'] = boso_share(D); R = R[(R.boso <= .5) & (R.pct == 20) & (R.len >= 50) & ((R.dv >= 2) | (R.de >= 2))]
    out = (f.index >= GAP[0]) & (f.index <= GAP[1])
    E = events(shape_ok(f).values & np.asarray(f.index.isin(R.t)) & ~out, f.index, 6)
    m = missing(D); ms = np.array([m[a:b].mean() for a, b in zip(E.start, E.end)]); E['miss'] = ms.round(2); print('抜けの条件の前', len(E)); E = E[~(ms > MISS_MAX)].reset_index(drop=True); E = E.join(cold_types(D, f, E)); print('冷気層の型分けの前', len(E), E.ctype.value_counts().to_dict(), '外す(型2)', E.start[E.ctype == 2].dt.strftime('%Y-%m-%d').tolist()); E = E[E.ctype != 2].reset_index(drop=True)
    E['sea'] = sea_wind(f, E).round(2); print('海岸の風の条件の前', len(E)); E = E[E.sea >= SEA_SHARE].reset_index(drop=True)
    X = pd.read_csv(f'{D}/events_226_judged.csv', parse_dates=['start', 'end']); C = T['CAD85']; span = list(zip(E.start, E.end)); ov = lambda q, a, b: q[(q.start <= b) & (q.end >= a)]
    E['old'] = [';'.join(f'{r.event}' + ('' if pd.isna(r.excluded) else f'(外した: {r.excluded})') for r in ov(X, a, b).itertuples()) for a, b in span]; E['new'] = E.old == ''; E['cad'] = [len(ov(C, a, b)) > 0 for a, b in span]
    E['hours'] = ((E.end - E.start) / pd.Timedelta('1h') + 1).astype(int)
    for k in ('kat', 'katm', 'kum', 'sfc'): E[k] = [round(f[k][a:b].median(), 1) for a, b in span]
    E['nokat'] = [round(f.kat[a:b].isna().mean(), 2) for a, b in span]; E['nokum'] = [round(f.kum[a:b].isna().mean(), 2) for a, b in span]
    g = R.groupby('t')[['G', 'len']].max().join(R.groupby('t')[['lat', 'lon']].mean()).reindex(f.index)
    for k in g: E[k] = [round(g[k][a:b].median(), 2) for a, b in span]
    E.insert(0, 'no', numbers(D, E)); E.to_csv(f'{D}/profile_events.csv', index=False)
    inn = lambda q: q[~((q.start >= GAP[0]) & (q.start <= GAP[1]))]   # 答えの方も同じ期間を除く
    print(f'{len(E)}事例、新しい {E.new.sum()}'); print({k: f'{hit(E, inn(v))}/{len(inn(v))}' for k, v in T.items()}); print('今の226(期間を除く)', len(inn(X)), {k: f'{hit(X, inn(v))}/{len(inn(v))}' for k, v in T.items()})
    q = E[(E.nokat > .5) | (E.nokum > .5)]; print('上空の片方がない事例', len(q)); print(q[['no', 'start', 'hours', 'kat', 'kum', 'nokat', 'nokum', 'new', 'old']].to_string(index=False))
