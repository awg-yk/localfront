"""kanto_single_isotherm_test.py の出力を、今の線と比べてまとめる。
使い方: python3 kanto_single_isotherm_sum.py <出力.pkl> <data> <表.csv>"""
import sys, pickle
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from kanto_profile_eval import events
R = pickle.load(open(sys.argv[1], 'rb')); D = sys.argv[2]; h = pd.Timedelta('1h'); E = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end']); X = pd.read_csv(f'{D}/event_exclusions.csv').set_index('event'); idx = pd.date_range('2009-11-01', '2025-04-01', freq='h')
dist = lambda a, b: float(cKDTree(b).query(a)[0].mean()); P = [(e.event, t) for e in E.itertuples() for t in pd.date_range(e.start, e.end, freq='h') if t in R]; ev = set(P); o = {}
over = lambda V, W: np.array([((W.start <= b) & (W.end >= a)).any() for a, b in zip(V.start, V.end)]); ON = {}
for k in ('now', 'A', 'B', 'C'):
    m = [R[t][k][0] for _, t in P if R[t][k]]; J = [(dist(R[t + h][k][0]['xy'], R[t][k][0]['xy']), abs(R[t + h][k][0]['c'] - R[t][k][0]['c'])) for e, t in P if (e, t + h) in ev and R[t][k] and R[t + h][k]]; J = np.array(J)
    away = [dist(R[t][k][0]['xy'], np.concatenate([q['xy'] for q in R[t]['now']])) for _, t in P if R[t][k] and R[t]['now']]
    on = pd.Series(False, idx)
    for t, r in R.items(): on[t] = any(q['dt'] >= 5 for q in r[k])
    ON[k] = V = events(on.values, idx, 6); keep = over(E, V); lab = E.event[~keep & X.label.reindex(E.event).notna().values].tolist()
    o[k] = {'線がある時刻 %': round(len(m) / len(P) * 100, 1), '5 ℃以上の線がある時刻 %': round(np.mean([on[t] for _, t in P]) * 100, 1), '長さ km': np.median([q['len'] for q in m]).round(0), 'F': np.median([q['ff'] for q in m]).round(1), '温度傾度': np.median([q['G'] for q in m]).round(1), '今の線との離れ km 中央値': np.median(away).round(1), '離れ 20 km 超 %': round(np.mean(np.array(away) > 20) * 100, 1), '1時間のずれ km 中央値': np.median(J[:, 0]).round(1), '20 km 以上ずれる %': round((J[:, 0] >= 20).mean() * 100, 1), '1時間の温度の変化 ℃': np.nanmedian(J[:, 1]).round(2), '①〜③の事例': len(V), '今の①〜③になく加わる': int((~over(V, ON['now'])).sum()), '310のうち残る': int(keep.sum()), '目で確かめた57のうち消える': len(lab), '消える No.': ' '.join(map(str, lab))}
T = pd.DataFrame(o); T.to_csv(sys.argv[3]); print(len(P)); print(T.to_string())
