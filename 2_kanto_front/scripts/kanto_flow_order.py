"""検出の順序を ①風 → ②気温差 → 事例を選ぶ → ③前線の線 → ④総観規模の前線を外す にしたときの、段階ごとの数(2026-12-27、ユーザーの案)。
② は線を引く前なので、「関東のどこかの隣どうしの2地点(ドロネー、40 km 以内。10 km より近い組だけ ℃/10 km)で 5 ℃以上」で見る。採用した条件は「前線の線をはさむ組」。
使い方: python3 kanto_flow_order.py <hourly.pkl> <地点.csv> <data>"""
import sys, pickle
HP, SPT, D = sys.argv[1:4]; sys.argv = ['x', '', '', '', '', 'D']
import numpy as np, pandas as pd
import kanto_grid as K, kanto_profile_runs as PR, kanto_profile_events as PE, kanto_pair5_test as Q
from kanto_profile_eval import truth, hit, events
from kanto_common import load_stations
f = PR.flags(D); I = f.index; w = (f.sea_cho | f.sea_tat).values; P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = K.station_xy(S, N); T = np.array([P[n].temp[~P[n].index.duplicated()].reindex(I).values for n in N], float).T; del P; A, B = np.triu_indices(len(N), 1); k = Q.pairs(xy); A, B = A[k], B[k]; V = np.abs(T[:, A] - T[:, B]) / np.minimum(np.hypot(*(xy[A] - xy[B]).T), 10) * 10; a5 = pd.Series(np.nan_to_num(V, nan=-1).max(1).round(3) >= 5, I)
R = pd.read_csv(f'{D}/pair5_lines.csv.gz', parse_dates=['t']); R = R[R.k == 1]; c = R.groupby('t').c1.max().reindex(I); q = R.sort_values('len').groupby('t')[['dv', 'de']].last().reindex(I); g = (f.dep >= PE.COLD_H).astype(float).where(f.dep.notna()); line = np.asarray(I.isin(R.t)); X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); X3 = X[X.event <= 300]; C = pd.read_csv(f'{D}/paper_cases.csv'); TR = truth(D)
ins = lambda E, G: E[[bool(((G.start <= a) & (G.end >= b)).any()) for a, b in zip(E.start, E.end)]].reset_index(drop=True); ov = lambda E, G: int(sum(((G.start <= b) & (G.end >= a)).any() for a, b in zip(E.start, E.end)))
syn = lambda E: E[np.array([not (g[a:b].mean() >= PE.COLD_SHARE and not q.de[a:b].median() > q.dv[a:b].median() and f.turn[a:b].mean() <= -PE.TURN) for a, b in zip(E.start, E.end)], bool)].reset_index(drop=True)
print('全時刻', len(I), ' ①風', int(w.sum()), ' ②どこかで5℃', int(a5.sum()), ' ①かつ②', int((w & a5).sum()), ' 線', int((w & line).sum())); W = events(w, I, 6); print('①風が6時間以上', len(W)); O = []
def show(n, G, L):
    E = ins(L, G); F = syn(E); O.append(dict(案=n, 候補=len(G), 線が6時間以上=len(E), 総観の形を外す=len(F), 今の300=ov(X3, F), 新しい=sum(not ((X.start <= b) & (X.end >= a)).any() for a, b in zip(F.start, F.end)), 違う10=hit(F, TR['違う10']), CAD85=hit(F, TR['CAD85']))); return F
L = events(w & line, I, 6); f5 = lambda E, z: E[[bool(z[a:b].any()) for a, b in zip(E.start, E.end)]].reset_index(drop=True)
F1 = show('②気温差の条件なし', W, L); F2 = show('②どこかの隣どうしで、期間中に一度でも5℃', f5(W, a5), L); b = events(w & a5.values, I, 6); show('②どこかの隣どうしで、毎時5℃(6時間)', b, events(w & a5.values & line, I, 6)); F3 = f5(F1, c >= 5); print('採用した条件(線をはさむ組)', len(F3), ov(X3, F3)); F4 = f5(F1, a5); print('線の期間中にどこかで5℃', len(F4)); pd.options.display.width = 250; print(pd.DataFrame(O).to_string(index=False))
for n, F in (('案②', F2), ('線の期間中', F4)): z = F[[not ((F3.start == a) & (F3.end == b)).any() for a, b in zip(F.start, F.end)]]; print(n, '採用した条件にないもの', [(str(a)[:13], int((b - a) / pd.Timedelta('1h')) + 1, round(c[a:b].max(), 1), X[(X.start <= b) & (X.end >= a)].event.tolist()) for a, b in zip(z.start, z.end)])
G2 = f5(W, a5); E3 = ins(L, G2); E5 = f5(E3, c >= 5); F5 = syn(E5); same = set(zip(F5.start, F5.end)) == set(zip(F3.start, F3.end)); print('筋書き: ①風6時間', len(W), '→ ②どこかで5℃', len(G2), '→ ③線が6時間以上', len(E3), '→ 線をはさんで5℃', len(E5), '→ ④総観の形を外す', len(F5), ' 採用した条件と同じ事例か', same, ' 線のある事例を1つ以上含む候補', sum(((E5.start >= a) & (E5.end <= b)).any() for a, b in zip(G2.start, G2.end)))
