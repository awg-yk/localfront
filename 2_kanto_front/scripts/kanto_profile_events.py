"""上下の風の形と、緩めた温度傾度で、局地前線の候補の事例を作る(2026-12-22 ユーザーが採用)。
条件の全体を2つの型に分ける(2026-12-23 ユーザーの提案)。同じ型の条件を満たす時刻が6時間以上続く(1時間の途切れは可)ものを事例とし、2つの型の期間が重なるか続くときは1つにまとめる(ty = 南・東・南東)。
  共通(毎時): 線 = 前線形成(風が等温線を押し縮める強さ)の帯の真ん中を通る線のうち、前線形成 ≥ 1 ℃/100 km/時で温度傾度 上位20%以上の部分が50 km以上続くところ(kanto_front_line.py。2026-12-23 ユーザーが採用) / 熊谷の地上に海からの風がない(南風成分も東風成分も < 1 m/s) / 熊谷の上空900〜2700 m のどこかで南風 ≥ 1 m/s
  南の型: 寒気側から暖気側へ南風成分が増える線 / 勝浦の上空600〜1500 m の平均の南風 ≥ 2 m/s / 館山か勝浦の風速 ≥ 3 m/s で北寄りでない(事例の半分以上の時刻)
  東の型(CAD など): 寒気側から暖気側へ東風成分が増える線で、暖気側が東(勝浦の上空は問わない。勝浦も寒気に入るため。銚子の風は、線の条件でほぼ東寄りに決まるので使わない = 2026-12-23 ユーザーの提案)
  上空の観測がない時刻は、その地点の上空の条件を問わない。
  房総だけの線は使わない: 線の半分より多くが房総(35.55°N より南、139.8°E より東)にある線は除く(上総丘陵の坂畑などの冷え込みで出る線のため)。
事例: さらに、上空300〜3000 m の10層のうち観測が抜けている割合(勝浦と熊谷の平均)が、事例の平均で40%以下。
  冷気層の型分け(2026-12-23 ユーザーの提案): 熊谷の寒気の層(下から続く北風の層)が600 m 以上ある時刻が半分以上の事例を、1 CAD型 / 2 総観規模の前線型 / 3 冬型など に分け、2 だけを外す(cold_types)。
  抜け = 空気が乾いているなどで風を測れない高さ。前後12時間に1つも観測がなければ装置の停止とみなし、抜けに数えない。
除く期間: 2014-01-10 10時〜03-27 16時(熊谷と勝浦の両方の上空の観測がない。ユーザー判断 2026-12-22)。
出力: <data>/profile_events.csv(old = 重なる今の226事例の番号、new = 重なりなし、cad = 論文の方法の CAD と重なる、nokat/nokum = 上空の観測がない時刻の割合。番号 no は、最初に採用したときの271事例の番号 event_numbers.csv を期間の重なりで引き継ぐ。どれにも重ならない、または2つに分かれた事例の短い方は新しい番号)
使い方: python3 kanto_profile_events.py <data>"""
import sys
import numpy as np, pandas as pd
import kanto_grid as K, kanto_front_line as FL
from kanto_profile_runs import flags
from kanto_profile_eval import truth, hit, events
PCT, L_MIN, DUR, MISS_MAX = 20, 50, 6, .4
COLD_H, COLD_SHARE, TURN = 600, .5, 30   # 熊谷の寒気の層が厚い事例の型分け(cold_types)。総観規模の前線型だけを外す
SEA_SHARE = .5   # 南の型の海岸の風を満たす時刻の割合
LINE = {k: (lambda R, k=k: (R['ty'] == k) & FL.is_line(R)) for k in '南東'}
GAP = (pd.Timestamp('2014-01-10 10:00'), pd.Timestamp('2014-03-27 16:00'))


def shape_ok(f, ty):
    """型 ty(南・東)の、線のほかの毎時の条件を満たす時刻(上空の観測がない方は問わない)"""
    ge = lambda s, a: (s >= a) | s.isna(); ok = ge(f.kum, 1) & ~(f.sfc >= 1) & ~(f.sfcu <= -1); return ok & ge(f.katm, 2) if ty == '南' else ok


def sea_wind(f, E):
    """南の型の海岸の風(館山か勝浦)を満たす時刻の割合"""
    return np.array([f.sea_s[a:b].mean() for a, b in zip(E.start, E.end)])


def union(q):
    """型ごとの事例の表 {型: 表} を、期間が重なるか続くものをまとめて1つの表にする"""
    o = []
    for a, b, t in sorted((a, b, t) for t, E in q.items() for a, b in zip(E.start, E.end)):
        if o and a <= o[-1][1] + pd.Timedelta('1h'): o[-1][1] = max(o[-1][1], b); o[-1][2] |= {t}
        else: o.append([a, b, {t}])
    return pd.DataFrame([(a, b, ''.join(t for t in LINE if t in s)) for a, b, s in o], columns=['start', 'end', 'ty'])


def cold_types(D, f, E, ty=None):
    """熊谷の寒気の層が厚い事例(COLD_H m 以上の時刻が COLD_SHARE 以上。観測がない時刻は数えない)を分ける。
    1 = CAD型(前線を越えるときの地上風の変わり方が、南北より東西で大きい) / 2 = 総観規模の前線型(300〜3000 m の風向が反時計回りに TURN° 以上) / 3 = 冬型など(どちらでもない) / 0 = 厚くない
    戻り値: 型、厚い時刻の割合、風向の回り(°、時計回りが正)、風の変わり方の南風成分 dv と東風成分 de(毎時の一番長い線の、事例の中央値)。ty = 使う線の型(省くと両方)"""
    g = (f.dep >= COLD_H).astype(float).where(f.dep.notna()); q = pd.read_csv(f'{D}/profile_runs.csv.gz', parse_dates=['t']).iloc[front_lines(D, ty)[3]].sort_values('len').groupby('t')[['dv', 'de']].last().reindex(f.index); o = []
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


def front_lines(D, ty=None):
    """採用した条件(上下の風の形を除く)の線。ty = 型(南・東。省くと両方)。戻り値 t = 線の時刻(ns)、off・cells = 線 q の格子の番号は cells[off[q]:off[q + 1]]、sel = 条件を満たす線の番号"""
    R = pd.read_csv(f'{D}/profile_runs.csv.gz', parse_dates=['t']); z = np.load(f'{D}/profile_runs_cells.npz'); off = np.r_[0, np.cumsum(z['n'])]
    sel = np.flatnonzero(((R.pct == PCT) & (R.len >= L_MIN) & np.logical_or.reduce([LINE[k](R) for k in ([ty] if ty else LINE)]) & (boso_share(D) <= .5)).values); return R.t.values.astype('datetime64[ns]').astype(np.int64)[sel], off, z['cells'], sel


if __name__ == '__main__':
    D = sys.argv[1]; f = flags(D); T = truth(D); R = pd.read_csv(f'{D}/profile_runs.csv.gz', parse_dates=['t'])
    out = (f.index >= GAP[0]) & (f.index <= GAP[1]); m = missing(D); q = {}
    for ty in LINE:
        r = R.iloc[front_lines(D, ty)[3]]; E = events(shape_ok(f, ty).values & np.asarray(f.index.isin(r.t)) & ~out, f.index, DUR); n = [len(E)]
        E = E[~(np.array([m[a:b].mean() for a, b in zip(E.start, E.end)]) > MISS_MAX)].reset_index(drop=True); n.append(len(E)); c = cold_types(D, f, E, ty).ctype; print(ty, '外す(総観規模の前線型)', E.start[c == 2].dt.strftime('%Y-%m-%d').tolist()); E = E[c != 2].reset_index(drop=True); n.append(len(E))
        if ty == '南': E = E[sea_wind(f, E) >= SEA_SHARE].reset_index(drop=True); n.append(len(E))
        q[ty] = E; print(f'{ty}の型: 6時間以上 → 抜け → 冷気層の型 → 海岸の風', n)
    E = union(q); R = R.iloc[front_lines(D)[3]]; E['miss'] = [round(m[a:b].mean(), 2) for a, b in zip(E.start, E.end)]; E = E.join(cold_types(D, f, E)); print('まとめた事例', len(E), E.ty.value_counts().to_dict())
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
