"""検出した事例(kanto_profile_events.py)から、局地前線ではないと判定済みの事例を外して、解析に使う事例を決める(2026-12-22 採用)。

外すもの: 天気図と上空の風を見たユーザーの判定(以前の226事例の番号で記録。events_226_judged.csv の label)で「総観規模の前線」「局地前線ではない」とした事例に重なるか、その前後6時間以内に続く事例(条件を変えて期間が短くなったときに、判定が外れないように)。
  ただし、外さないと判定・分類した以前の事例にも重なるときは残す(2つの事例が1つにつながったもの)。
  検出の条件を海からの風に変えたとき(2026-12-24)も、この判定はそのまま引き継ぐ(ユーザー)。
今の番号での目視の判定(events_judged_new.csv)は label に書く。天気図で確認して「総観規模の前線」とした事例は外す。
期間の途中で総観規模の寒冷前線が関東に入る事例(event_front_passage.csv。天気図で確かめた事例だけ、入った時刻 front_in を記録)は、入る前の時刻までで期間を切る。残りが6時間未満なら外す(理由「寒冷前線が入る前が6時間未満」。一覧の期間は切る前のまま)。
気温差の条件(2026-12-27、ユーザー。沿岸前線の定義 = 約5〜10 ℃/10 km、AMS Glossary): 海からの風(5 m/s 以上)が続く期間(1時間の途切れは可。長さは問わない。前線を引く前の候補)のうちに、関東のどこかの隣どうしの2地点の気温差が一度でも T_MIN 以上になること(pair5_any.csv.gz。kanto_pair_any.py)。前線の線をはさむ組かどうかは問わない。
  手順の説明の順序は ①風(続く時間は問わない) → ②気温差 → 事例を選ぶ → ③前線の線が6時間以上続く → ④総観規模の前線を外す。ここでは③のあとの事例に②を当てはめるが、結果は同じ(kanto_flow_order.py)
入力: <data>/profile_events.csv、events_226_judged.csv、events_judged_new.csv、event_front_passage.csv、pair5_any.csv.gz、毎時の風(kanto_profile_runs.flags)
出力: <data>/event_exclusions.csv(全事例の一覧と、外した理由)、<data>/speed_spans.csv(残した事例だけ。以後の解析はこれを読む)。番号 event は profile_events.csv の no。
使い方: python3 kanto_event_select.py <data>
"""
import sys
import pandas as pd
import kanto_profile_runs as PR
from kanto_profile_eval import events
BAD = ('総観規模の前線', '局地前線ではない'); PAD = pd.Timedelta('6h'); MIN_H = 6; T_MIN = 5.0



def pair_max(D, E):   # 事例を含む、海からの風の候補の期間での、隣どうしの気温差の最大(E の start・end は前線の前で切る前でも後でもよい)
    f = PR.flags(D); W = events((f.sea_cho | f.sea_tat).values, f.index, 1); c = pd.read_csv(f'{D}/pair5_any.csv.gz', parse_dates=['t']).set_index('t')['dt']; o = []
    for a, b in zip(E.start, E.end): w = W[(W.start <= a) & (W.end >= b)]; assert len(w) == 1, (a, b); o.append(c[w.start.iloc[0]:w.end.iloc[0]].max())
    return o


if __name__ == '__main__':
    D = sys.argv[1]; E = pd.read_csv(f'{D}/profile_events.csv', parse_dates=['start', 'end']).rename(columns=dict(no='event')); J = pd.read_csv(f'{D}/events_226_judged.csv', parse_dates=['start', 'end']); lab, exc = [], []
    for r in E.itertuples():
        q = J[(J.start <= r.end) & (J.end >= r.start)]; b = J[J.label.isin(BAD) & (J.start <= r.end + PAD) & (J.end >= r.start - PAD)]; ok = q[q.excluded.isna()]
        lab.append(';'.join(dict.fromkeys(q.label.dropna()))); exc.append(b.label.iloc[0] if len(b) and not len(ok) else '')
        if len(b) and len(ok): print('残す(以前の外した事例と残した事例の両方に重なる):', r.event, r.start, q[['event', 'label', 'excluded']].values.tolist())
    U = pd.read_csv(f'{D}/events_judged_new.csv').set_index('event').label; lab = [U.get(e, '') or l for l, e in zip(lab, E.event)]; exc = [x or ('総観規模の前線' if '天気図で確認' in U.get(e, '') and U.get(e, '').startswith('総観規模の前線') and '局地前線' not in U.get(e, '') else '') for x, e in zip(exc, E.event)]; E['label'], E['excluded'] = lab, exc; 
    for r in pd.read_csv(f'{D}/event_front_passage.csv', parse_dates=['front_in']).itertuples():
        i = E.index[E.event == r.event]; e = r.front_in - pd.Timedelta('1h')
        if not len(i) or E.end[i[0]] <= e: print('前線が入る前に終わっている(切らない)か、事例がない:', r.event); continue
        i = i[0]; n = int((e - E.start[i]) / pd.Timedelta('1h')) + 1; assert E.start[i] <= e, r
        if n < MIN_H: E.loc[i, 'excluded'] = '寒冷前線が入る前が6時間未満'
        else: E.loc[i, ['end', 'hours']] = [e, n]
    E['dt_max'] = pair_max(D, E); E.loc[(E.excluded == '') & ~(E.dt_max >= T_MIN), 'excluded'] = '気温差が5 ℃に達しない'
    E.to_csv(f'{D}/event_exclusions.csv', index=False); k = E[E.excluded == '']; k[['event', 'start', 'end', 'ty']].to_csv(f'{D}/speed_spans.csv', index=False)
    print('型', k.ty.value_counts().to_dict()); print('検出', len(E), ' 外した', E.excluded[E.excluded != ''].value_counts().to_dict(), ' 残り', len(k)); print('残した事例: 目で確かめた', int((k.label != '').sum()), ' 未確認', int((k.label == '').sum()), ' 以前の226事例に重なる', int((~k.new).sum()), ' 新しい', int(k.new.sum()), ' CAD(論文)と重なる', int(k.cad.sum()), ' 2022-10以降の未確認', int(((k.label == '') & (k.start >= '2022-10-01')).sum()))
