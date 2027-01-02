"""期間を2009/10の冬より前へ延ばすと、①② を満たす事例がどれだけ増えるか(2027-01-02、ユーザーの質問「2005年から2025年までにした方が良いか」)。今の条件を、2003/04〜2024/25 の11〜3月に使う(総観規模の前線は外す前。採用した事例は変えない)。
館山の風の観測条件が2009年3月に変わった影響を見るため、① を満たすのが銚子か館山だけかに分け、古い冬の館山のしきい値を下げた場合も計算する
使い方: python3 kanto_longer_period_test.py <hourly.pkl> <地点.csv>"""
import sys, pickle
import numpy as np, pandas as pd
import kanto_grid as K, kanto_pair_count as PC, kanto_profile_runs as PR
from kanto_common import load_stations

if __name__ == '__main__':
    HP, SPT = sys.argv[1:3]; P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = np.asarray(K.station_xy(S, N), float); I = pd.date_range('2003-11-01', '2025-03-31 23:00', freq='h'); I = I[I.month.isin([11, 12, 1, 2, 3])]
    g = lambda k: np.array([P[n][k][~P[n].index.duplicated()].reindex(I).values for n in N], float).T; T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); V, U = np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd)); n = pd.Series(PC.counted(T, V, U, xy, *PC.net(S, N, xy))[2].sum(1), I); w = lambda t: t.year - (t.month < 7); wn = np.array([w(t) for t in I])
    def sea(nm, k, lim):
        j = N.index(nm); a, b = PR.SEA_DIR[k]; d = np.degrees(wd[:, j]) % 360; return pd.Series((ws[:, j] >= lim) & (((d - a + 5) % 360) <= b - a + 10) & (ws[:, j] > 0), I)
    cho, tat = sea('銚子', 'cho', PR.SEA), sea('館山', 'tat', PR.SEA); O = {}
    for nm, s in (('今の条件', cho | tat), ('銚子だけ', cho), ('館山だけ', tat), ('古い冬の館山 4.2 m/s', cho | sea('館山', 'tat', 4.2) & (I < '2009-03-01') | tat)):
        q = PC.clusters(PC.met(s, n)); O[nm] = q.start.map(w).value_counts().reindex(range(2003, 2025), fill_value=0)
    O = pd.DataFrame(O); O['館山5m/s以上の時間'] = [int(tat[wn == y].sum()) for y in O.index]; O['銚子5m/s以上の時間'] = [int(cho[wn == y].sum()) for y in O.index]; O['館山の平均風速'] = [np.nanmean(ws[wn == y, N.index('館山')]).round(2) for y in O.index]
    print(O.to_string()); print(pd.DataFrame({'2003〜2004': O.loc[2003:2004].mean(), '2005〜2008': O.loc[2005:2008].mean(), '2009〜2024': O.loc[2009:].mean(), 'ばらつき(2009〜)': O.loc[2009:].std()}).round(1).to_string()); print('計 2005〜2008', O.loc[2005:2008].sum().to_dict(), '2009〜2024', O.loc[2009:, '今の条件'].sum())
