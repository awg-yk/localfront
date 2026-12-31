"""海からの風(藤部 1990・1992)と前線ライン(kanto_front_line.py)で、局地前線の事例を検出する(2026-12-24 ユーザーが採用。以前は熊谷の上下の風で選んでいた。その版は b96880c:archive/4_condition_tests/scripts/kanto_profile_events.py)。
次の3つをすべて満たす時刻が6時間以上続く(1時間の途切れは可)ものを事例とする(2026-12-27 確定。説明では ①風 ②気温差 ③不連続線 の順に書く)。
  1. 海からの風: 銚子が北北東〜南西で 5 m/s 以上、または館山が東〜西で 5 m/s 以上
     (銚子の東北東〜南西と館山の東〜西南西・風速は Fujibe (1992) の海からの流れ込みの条件、館山の西は岡 (修士論文) の範囲 東〜南〜西 による(西岸の館山では西風も海を渡ってくる)。銚子の北北東〜東北東は Fujibe (1990) の NE レジーム)
  2. 線: 風の境目(南風か東風の成分が、寒気側の 1 m/s 未満から暖気側の 1 m/s 以上に変わる所)が20 km以内に並び、暖気側が海からの風の来る側(南風の境目なら南寄り、東風の境目なら東寄り)を向く部分が50 km以上続く等温線のうち、温度傾度の合計(線に沿った平均 × 長さ)が一番大きいもの(1時刻に1本。kanto_front_line.py。2026-12-30 から)。続く時刻の線の離れは20 km以内とし、その中で温度傾度の合計の和が一番大きくなるように選ぶ(kanto_profile_runs.py)。離れが20 kmを超えて続かないときは、そこで事例を分ける。
  3. 気温差: 2 の線をはさむ(結ぶ線分が線と交わる。kanto_pair5_test.sides)隣どうしの2地点(ドロネーの網、40 km 以内)の1組以上で、気温差(暖気側 − 寒気側。10 km より近い組だけ ℃/10 km)が T_MIN = 5 ℃ 以上(profile_runs.csv.gz の c1)。沿岸前線の定義(約5〜10 ℃/10 km、AMS Glossary)による。届かない時刻は局地前線とみなさない
外すもの: 総観規模の前線の形 = 熊谷の寒気の層(下から続く北風の層)が600 m 以上ある時刻が半分以上で、風向が上空へ反時計回りに30°以上回る事例。CAD型(線を越えるときの風の変わり方が、南北より東西で大きい)は外さない。熊谷の上空の観測がない事例は判定できないので外さない(nowp = 1)。目で局地前線と確かめた事例(events_judged_new.csv)は、この自動の判定では外さない。
使わないもの(2026-12-24 にやめた。ユーザーの判断): 熊谷の地上風(寒気側の弱い風は向きが定まらず、海からの風に見えることがある)、熊谷の上空の南風(満たさない事例の多くは西風)、上空の観測の抜けの割合と2014年1〜3月の除外(よい事例でも拾えない)、館山の 2 m/s。
出力: <data>/profile_events.csv(no 番号、ctype 冷気層の型、old = 重なる以前の226事例の番号、new = 重なりなし、cad = 論文の方法の CAD と重なる、cho・tat = 銚子・館山の海からの風がある時刻の割合。番号は event_numbers.csv を期間の重なりで引き継ぎ、重ならない事例は新しい番号)
使い方: python3 kanto_profile_events.py <data>"""
import sys
import numpy as np, pandas as pd
import kanto_front_line as FL
from kanto_profile_runs import flags
from kanto_profile_eval import truth, hit, events
PCT, L_MIN, DUR, T_MIN = 100, 50, 6, 5.0   # PCT 100 = 温度傾度のしきい値なし(kanto_profile_runs.py)
COLD_H, COLD_SHARE, TURN = 600, .5, 30   # 総観規模の前線の形(cold_types)
SEEN = r'局地前線に見える|局地前線\(|局地前線だけ|CAD|暖域内の局地前線|冬型の気圧配置による局地前線|総観規模の前線の影響を受けた局地前線|判断できない\(天気図では寒冷前線の位置が不明'
LINE = {k: (lambda R, k=k: R['ty'] == k) for k in '南東'}


def pair_line(D, t):
    """線をはさむ隣どうしの気温差の、毎時の最大(線かはさむ組がない時刻は NaN)。使う線は front_lines の線だけ"""
    R = pd.read_csv(f'{D}/profile_runs.csv.gz', parse_dates=['t']).iloc[front_lines(D)[3]]; return R.groupby('t').c1.max().reindex(t)


def satisfied(D, f):
    """3つの条件をすべて満たす時刻の、線のつながりの番号(毎時。満たさない時刻は 0)。続く線の離れが20 kmを超えると、別のつながりになる"""
    R = pd.read_csv(f'{D}/profile_runs.csv.gz', parse_dates=['t']); R = R[R.core == 1]; w = f.sea_cho | f.sea_tat; assert w[R.t].all() and (R.c1 >= T_MIN).all() and (R.len >= L_MIN).all()
    return R.groupby('t').chain.first().reindex(f.index).fillna(0).astype(int)


def detect(c):
    """つながりごとに、6時間以上(1時間の途切れは可)続くものを事例とする"""
    E = [events((q == k).values, q.index, DUR) for k, q in ((k, c[g.index[0]:g.index[-1]]) for k, g in c[c > 0].groupby(c[c > 0]))]; return pd.concat([e for e in E if len(e)]).sort_values('start').reset_index(drop=True)


def cold_types(D, f, E):
    """熊谷の寒気の層が厚い事例(COLD_H m 以上の時刻が COLD_SHARE 以上。観測がない時刻は数えない)を分ける。
    1 = CAD型(前線を越えるときの地上風の変わり方が、南北より東西で大きい) / 2 = 総観規模の前線型(300〜3000 m の風向が反時計回りに TURN° 以上) / 3 = 冬型など(どちらでもない) / 0 = 厚くない(観測がない事例も 0)
    戻り値: 型、厚い時刻の割合、風向の回り(°、時計回りが正)、風の変わり方の南風成分 dv と東風成分 de(毎時の一番長い線の、事例の中央値)"""
    g = (f.dep >= COLD_H).astype(float).where(f.dep.notna()); q = pd.read_csv(f'{D}/profile_runs.csv.gz', parse_dates=['t']).iloc[front_lines(D)[3]].sort_values('len').groupby('t')[['dv', 'de']].last().reindex(f.index); o = []
    for a, b in zip(E.start, E.end):
        sh, tn, dv, de = g[a:b].mean(), f.turn[a:b].mean(), q.dv[a:b].median(), q.de[a:b].median(); o.append((0 if not sh >= COLD_SHARE else 1 if de > dv else 2 if tn <= -TURN else 3, round(sh, 2), round(tn, 0), round(dv, 1), round(de, 1)))
    return pd.DataFrame(o, columns=['ctype', 'cold_share', 'turn', 'dv', 'de'], index=E.index)


def confirmed(D, E):
    """目で局地前線と確かめた事例(SEEN で始まる判定)に重なるか"""
    N = pd.read_csv(f'{D}/event_numbers.csv', parse_dates=['start', 'end']).merge(pd.read_csv(f'{D}/events_judged_new.csv').rename(columns=dict(event='no')), on='no'); N = N[N.label.str.match(SEEN)]; return [bool(((N.start <= b) & (N.end >= a)).any()) for a, b in zip(E.start, E.end)]


def numbers(D, E):
    """event_numbers.csv の番号を、期間の重なりが一番長い事例に引き継ぐ"""
    N = pd.read_csv(f'{D}/event_numbers.csv', parse_dates=['start', 'end']); q = sorted(((min(e.end, n.end) - max(e.start, n.start), e.Index, n.no) for e in E.itertuples() for n in N.itertuples() if e.start <= n.end and e.end >= n.start), key=lambda x: (-x[0], x[1])); o = {}
    for _, i, no in q:
        if i not in o and no not in o.values(): o[i] = no
    x = max(N.no)
    for i in E.index:
        if i not in o: x += 1; o[i] = x; print('新しい番号', x, E.start[i])
    return [o[i] for i in E.index]


def front_lines(D, ty=None):
    """3つの条件を満たす時刻の線(core = 1)。ty = 型(南・東。省くと両方)。戻り値 t = 線の時刻(ns)、off・cells = 線 q の格子の番号は cells[off[q]:off[q + 1]]、sel = 条件を満たす線の番号"""
    R = pd.read_csv(f'{D}/profile_runs.csv.gz', parse_dates=['t']); z = np.load(f'{D}/profile_runs_cells.npz'); off = np.r_[0, np.cumsum(z['n'])]
    sel = np.flatnonzero(((R.core == 1) & (R.pct == PCT) & (R.len >= L_MIN) & np.logical_or.reduce([LINE[k](R) for k in ([ty] if ty else LINE)])).values); return R.t.values.astype('datetime64[ns]').astype(np.int64)[sel], off, z['cells'], sel


if __name__ == '__main__':
    D = sys.argv[1]; f = flags(D); T = truth(D); R = pd.read_csv(f'{D}/profile_runs.csv.gz', parse_dates=['t']).iloc[front_lines(D)[3]]
    E = detect(satisfied(D, f)); n = len(E); E = E.join(cold_types(D, f, E)); syn = (E.ctype == 2) & ~np.array(confirmed(D, E)); print('外す(総観規模の前線の形)', E.start[syn].dt.strftime('%Y-%m-%d').tolist()); E = E[~syn].reset_index(drop=True); print('6時間以上', n, ' 総観規模の前線の形を外す', len(E)); E.insert(2, 'ty', '南東')
    X = pd.read_csv(f'{D}/events_226_judged.csv', parse_dates=['start', 'end']); C = T['CAD85']; span = list(zip(E.start, E.end)); ov = lambda q, a, b: q[(q.start <= b) & (q.end >= a)]
    E['old'] = [';'.join(f'{r.event}' + ('' if pd.isna(r.excluded) else f'(外した: {r.excluded})') for r in ov(X, a, b).itertuples()) for a, b in span]; E['new'] = E.old == ''; E['cad'] = [len(ov(C, a, b)) > 0 for a, b in span]
    E['hours'] = ((E.end - E.start) / pd.Timedelta('1h') + 1).astype(int); E['cho'], E['tat'] = ([round(f[k][a:b].mean(), 2) for a, b in span] for k in ('sea_cho', 'sea_tat')); E['nowp'] = [int(f.dep[a:b].notna().sum() == 0) for a, b in span]
    g = R.groupby('t')[['G', 'len']].max().join(R.groupby('t')[['lat', 'lon']].mean()).reindex(f.index)
    for k in g: E[k] = [round(g[k][a:b].median(), 2) for a, b in span]
    E.insert(0, 'no', numbers(D, E)); E.to_csv(f'{D}/profile_events.csv', index=False)
    print(f'{len(E)}事例、以前の226事例に重ならない {E.new.sum()}、上空の観測なし {E.nowp.sum()}'); print({k: f'{hit(E, v)}/{len(v)}' for k, v in T.items()})
