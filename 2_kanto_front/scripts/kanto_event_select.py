"""検出した226事例(候補)から、局地前線ではない事例を外して、解析に使う事例を決める(先生の助言④)。

外す理由(上から順に当てはめる。事例の番号は変えない):
  1. 総観規模の前線   … 天気図と上空の風を見たユーザーの判定(synoptic_judged.csv)
  2. 局地前線ではない … 同じ判定(放射冷却だけで、上空に暖気移流がないもの)
  3. 上空に南風なし   … まだ目で確かめていない事例のうち、勝浦のウィンドプロファイラ(394〜985 m)の南風成分の、事例の期間の中央値が 1.5 m/s 未満。
                        Ohara and Yamazaki (2024) の方法の CAD の期間と重なる事例は残す。勝浦の観測がない事例も残す。
1.5 m/s は、判定した事例(局地前線はすべて 1.9 以上、局地前線ではない事例はすべて 1.1 以下)と全事例の分布の谷から決めた。
入力: <data>/speed_spans_all.csv、speed_hourly_all.csv(kanto_speed.py)、synoptic_judged.csv、synoptic_judged_features.csv(v_kat)、cad_ohara_events.csv
出力: <data>/event_exclusions.csv(全226事例の一覧と、外した理由)、<data>/speed_spans.csv、speed_hourly.csv(残した事例だけ。以後の解析はこれを読む)
使い方: python3 kanto_event_select.py <data>
"""
import sys
import pandas as pd
V_MIN = 1.5
D = sys.argv[1]
S = pd.read_csv(f'{D}/speed_spans_all.csv', parse_dates=['start', 'end'])
J = pd.read_csv(f'{D}/synoptic_judged.csv').set_index('event').label
v = pd.read_csv(f'{D}/synoptic_judged_features.csv').set_index('event').v_kat
C = pd.read_csv(f'{D}/cad_ohara_events.csv'); C = C.assign(start=pd.to_datetime(C.start, format='%Y-%m-%d %H'), end=pd.to_datetime(C.end, format='%Y-%m-%d %H'))
S['label'] = S.event.map(J); S['v_katsuura'] = S.event.map(v)
S['cad'] = [bool(((C.start <= b) & (C.end >= a)).any()) for a, b in zip(S.start, S.end)]


def reason(r):
    if r.label in ('総観規模の前線', '局地前線ではない'): return r.label
    if pd.isna(r.label) and r.v_katsuura < V_MIN and not r.cad: return '上空に南風なし'
    return ''


S['excluded'] = [reason(r) for r in S.itertuples()]
S.to_csv(f'{D}/event_exclusions.csv', index=False)
keep = S[S.excluded == '']
keep[['event', 'start', 'end']].to_csv(f'{D}/speed_spans.csv', index=False)
H = pd.read_csv(f'{D}/speed_hourly_all.csv'); H[H.event.isin(keep.event)].to_csv(f'{D}/speed_hourly.csv', index=False)
print('候補', len(S), ' 外した', S.excluded[S.excluded != ''].value_counts().to_dict(), ' 残り', len(keep))
print('残した事例: 目で確かめた', int(keep.label.notna().sum()), ' 未確認', int(keep.label.isna().sum()), '(うち勝浦の観測なし', int((keep.label.isna() & keep.v_katsuura.isna()).sum()), ') CAD と重なる', int(keep.cad.sum()))
print('南風なしで残した CAD', keep.event[(keep.v_katsuura < V_MIN) & keep.cad].tolist(), ' 2022-10以降の未確認', int((keep.label.isna() & (keep.start >= '2022-10-01')).sum()))
