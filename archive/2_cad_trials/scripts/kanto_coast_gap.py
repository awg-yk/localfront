"""海岸と内陸の観測点の気温差で、CAD の沿岸前線を検出する(試行)。補間は使わない。

【気温差】 海岸の地点の平均 − 内陸の地点の平均(標高は 5 ℃/km で海面に直す。藤部 1990 と同じ)。地点の組を変えて頑健さを見る。
【検出】 気温差がしきい値(2・3・4 ℃)以上の状態が6時間以上続く(1時間の途切れは可)。
  (1) CAD(Ohara and Yamazaki 2024 の方法)の期間の中だけで見る。
  (2) CAD の期間に限らず全期間で見る。(2') さらに、事例の中の昼(10〜15時)に気温差がしきい値以上の時刻が3時間以上ある。
【比べる相手】 各 CAD を 7・14・21 日ずらした同じ時刻・同じ長さの期間(CAD と重なるものは除く)で、(1) と同じ条件を満たす割合。
  (3) 藤部 (1990) の測線で、隣どうしの気温差の最大が 3 ℃ 以上。
出力: <data>/coast_gap.md、<data>/coast_gap_events.csv(既定の組・3 ℃・CAD の期間の中)、<data>/coast_gap_fujibe1990.csv(藤部の測線・気温差だけ・CAD の期間の中)
使い方: python3 kanto_coast_gap.py <hourly.pkl> <stations.csv> <data>
"""
import sys, pickle
import numpy as np, pandas as pd
from kanto_grid_cells import event_spans

A = pickle.load(open(sys.argv[1], 'rb')); S = pd.read_csv(sys.argv[2]).set_index('地点名'); D = sys.argv[3]
IDX = pd.date_range('2009-11-01 01:00', '2025-04-01 00:00', freq='h'); INW = pd.Series(IDX.month.isin([11, 12, 1, 2, 3]), index=IDX); HR = pd.Series(IDX.hour, index=IDX)
SETS = {'既定: 銚子・鹿嶋・横芝光 − 成田・佐倉・我孫子': (['銚子', '鹿嶋', '横芝光'], ['成田', '佐倉', '我孫子']),
        '銚子を除く: 鹿嶋・横芝光 − 成田・佐倉・我孫子': (['鹿嶋', '横芝光'], ['成田', '佐倉', '我孫子']),
        '銚子だけ: 銚子 − 成田・佐倉・我孫子': (['銚子'], ['成田', '佐倉', '我孫子']),
        '内陸を広く: 銚子・鹿嶋・横芝光 − 我孫子・さいたま・越谷・久喜': (['銚子', '鹿嶋', '横芝光'], ['我孫子', 'さいたま', '越谷', '久喜'])}
for a, b in SETS.values():
    for n in a + b: assert n in A and n in S.index, n
t0 = lambda n: A[n].temp.reindex(IDX) + S.loc[n, '標高(m)'] * 0.005
C = pd.read_csv(f'{D}/cad_ohara_events.csv', parse_dates=['start', 'end']); cad = pd.Series(False, index=IDX)
for r in C.itertuples(): cad[r.start:r.end] = True
B = pd.read_csv(f'{D}/nm_events_base.csv', parse_dates=['start', 'end'])
Lb = pd.read_csv(f'{D}/front_event_labels.csv'); Lb['d'] = pd.to_datetime(Lb.date, errors='coerce'); Lb = Lb[Lb.d.notna()]
GOOD = [1023, 1028, 1039, 1079, 1084]
EV = [(r.start, r.end) for r in C.itertuples()]; CT = []
for s, e in EV:
    for d in (-21, -14, -7, 7, 14, 21):
        a, b = s + pd.Timedelta(days=d), e + pd.Timedelta(days=d)
        if a >= IDX[0] and b <= IDX[-1] and INW[a] and INW[b] and not cad[a:b].any(): CT.append((a, b))


def spans(f): return [(a, b) for a, b in event_spans(f, 6, 1)]
def ov(E, a, b): return any(s <= b and e >= a for s, e in E)


L = ['# 海岸と内陸の観測点の気温差で CAD の沿岸前線を検出する(試行)', '', f'16冬、11〜3月。CAD {len(EV)}事例、比べる相手 {len(CT)}期間。6時間以上続くもの。', '',
     '## (1) CAD の期間の中だけで見る', '', '| 地点の組 | 気温差 | 検出された CAD | 相手の期間で満たす割合 | よい5事例 | 226事例と重ならない数 |', '|---|---|---|---|---|---|']
L2 = ['', '## (2) CAD の期間に限らず見る', '', '| 地点の組 | 気温差 | 昼の条件 | 1冬の事例数 | CAD と重なる事例の割合 | 拾えた CAD | 目視: 前線でない |', '|---|---|---|---|---|---|---|']
for lab, (co, inl) in SETS.items():
    gap = sum(t0(n) for n in co) / len(co) - sum(t0(n) for n in inl) / len(inl)
    for thr in (2, 3, 4):
        f = (gap >= thr) & INW
        inC = lambda W: [spans(f[a:b]) for a, b in W]
        hit = [bool(x) for x in inC(EV)]; hc = [bool(x) for x in inC(CT)]
        new = sum(h and not ((B.start <= b) & (B.end >= a)).any() for h, (a, b) in zip(hit, EV))
        L.append(f'| {lab} | {thr} ℃ | {sum(hit)}/85 | {np.mean(hc) * 100:.0f}% | {",".join(str(n) for n in GOOD if hit[n - 1001]) or "-"} | {new} |')
        if lab.startswith('既定') and thr == 3:
            rows = []
            for i, (h, (a, b)) in enumerate(zip(hit, EV)):
                sp = spans(f[a:b])
                rows.append(dict(no=1001 + i, start=a, end=b, detected=h, front_start=sp[0][0] if sp else None, front_end=sp[-1][1] if sp else None,
                                 gap_median=round(gap[a:b].median(), 1), gap_max=round(gap[a:b].max(), 1), hours=int(f[a:b].sum()),
                                 fr=' '.join(str(j) for j in B.index[(B.start <= b) & (B.end >= a)])))
            pd.DataFrame(rows).to_csv(f'{D}/coast_gap_events.csv', index=False)
        E = spans(f)
        for day in (False, True):
            X = [(a, b) for a, b in E if not day or int((f[a:b] & HR[a:b].between(10, 15)).sum()) >= 3]
            nf = sum(ov(X, d, d + pd.Timedelta('23h')) for d in Lb[Lb.label == 'not_front'].d)
            L2.append(f'| {lab} | {thr} ℃ | {"昼に3時間以上" if day else "なし"} | {len(X) / 16:.1f} | {np.mean([cad[a:b].any() for a, b in X]) * 100:.0f}% | {sum(ov(X, a, b) for a, b in EV)}/85 | {nf}/7 |')
open(f'{D}/coast_gap.md', 'w').write('\n'.join(L + L2) + '\n'); print('\n'.join(L + L2))

# (3) 藤部 (1990) の測線: 銚子−香取(佐原)−我孫子−さいたま(浦和)−寄居。隣どうしの気温差(海側 − 内陸側、5 ℃/km で海面に直す)の最大が 3 ℃ 以上なら、その区間に前線がある
LN = ['銚子', '香取', '我孫子', 'さいたま', '寄居']; TT = pd.DataFrame({n: t0(n) for n in LN})
dT = pd.DataFrame({f'{a}−{b}': TT[a] - TT[b] for a, b in zip(LN[:-1], LN[1:])}); mx = dT.max(axis=1); pos = dT.fillna(-99).idxmax(axis=1)
ch = A['銚子'].reindex(IDX); onsh = (ch.ws >= 5) & ch.wd.between(22.5, 157.5)
L3 = ['', '## (3) 藤部 (1990) の測線(隣どうしの差の最大 ≥ 3 ℃、6時間以上)', '', '| 条件 | 検出された CAD(期間の中) | 相手の期間で満たす割合 | よい5事例 | 226事例と重ならない数 | 期間を限らないときの1冬の事例数 | そのうち CAD と重なる割合 |', '|---|---|---|---|---|---|---|']
hits = {}
for lab, f in (('気温差だけ', (mx >= 3) & INW), ('気温差 + 銚子の風(北北東〜南南東、5 m/s 以上)', (mx >= 3) & onsh & INW)):
    hit = [bool(spans(f[a:b])) for a, b in EV]; hc = [bool(spans(f[a:b])) for a, b in CT]; E = spans(f)
    new = sum(h and not ((B.start <= b) & (B.end >= a)).any() for h, (a, b) in zip(hit, EV))
    L3.append(f'| {lab} | {sum(hit)}/85 | {np.mean(hc) * 100:.0f}% | {",".join(str(n) for n in GOOD if hit[n - 1001]) or "-"} | {new} | {len(E) / 16:.1f} | {np.mean([cad[a:b].any() for a, b in E]) * 100:.0f}% |')
    hits[lab] = hit
    if lab == '気温差だけ':
        rows = []
        for i, (h, (a, b)) in enumerate(zip(hit, EV)):
            sp = spans(f[a:b]); w = f[a:b]
            rows.append(dict(no=1001 + i, start=a, end=b, detected=h, front_start=sp[0][0] if sp else None, front_end=sp[-1][1] if sp else None, hours=int(w.sum()),
                             max_gap=round(mx[a:b].max(), 1), where=(pos[a:b][w].value_counts().index[0] if w.any() else ''), fr=' '.join(str(j) for j in B.index[(B.start <= b) & (B.end >= a)])))
        Z = pd.DataFrame(rows); Z.to_csv(f'{D}/coast_gap_fujibe1990.csv', index=False)
Z['detected_wind'] = list(hits.values())[1]; Z.to_csv(f'{D}/coast_gap_fujibe1990.csv', index=False)
x = pos[cad & (mx >= 3)].value_counts(normalize=True).mul(100).round().astype(int).to_dict()
L3 += ['', f'CAD の時刻のうち前線がある割合 {(mx[cad] >= 3).mean() * 100:.0f}%。前線のある区間(%): {x}']
open(f'{D}/coast_gap.md', 'a').write('\n'.join(L3) + '\n'); print('\n'.join(L3))
