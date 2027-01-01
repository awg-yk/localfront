"""②を「5 ℃以上の隣どうしの組が M 本以上」にしたらどうなるかの試し(2027-01-01、ユーザーの質問)。①と同時に6時間以上。風つき = 組の暖かい側だけに、海からの風の成分(南風か東風)が1 m/s以上ある組だけを数える。
使い方: python3 kanto_pair_count_test.py <hourly.pkl> <地点.csv> <data>"""
import sys; sys.argv.append('-')
exec(open(__file__.replace('kanto_pair_count_test', 'kanto_pair_length_test')).read().split('if __name__')[0])
d = T[:, A] - T[:, B]; v = np.nan_to_num((np.abs(d) / np.minimum(DS, 10) * 10).round(3)) >= 5; h = np.where(d > 0, A, B); c = np.where(d > 0, B, A); r = np.arange(len(T))[:, None]
W = ((V[r, h] >= 1) & (V[r, c] < 1)) | ((-U[r, h] >= 1) & (-U[r, c] < 1)); base = PE.detect(PE.satisfied(D, f)); X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); J = X[X.excluded.isna() & (X.event < 900)]; C = J[J.label.notna()]
hit = lambda E, G: int(sum(((G.start <= b) & (G.end >= a)).any() for a, b in zip(E.start, E.end)))
for nm, q in (('全体の本数', v.sum(1)), ('風つき', (v & W).sum(1))):
    for m in (1, 2, 3, 4, 5, 6, 8, 10): E = events(w & (q >= m), I, 6); print(nm, m, '事例', len(E), ' 294のうち', hit(J, E), ' 確認済み57のうち', hit(C, E), ' 新しい', len(E) - hit(E, base))
