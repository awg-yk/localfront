"""試し(2026-12-23、ユーザーの提案): 高さとともに風向が時計回り(暖気移流)か反時計回り(寒気移流)かで、総観規模の前線と局地前線を分けられるかを調べる。
回り = 隣り合う観測のある高度の風向の差(−180〜180°)を、下から上へ足したもの(時計回りが正)。風速 2 m/s 未満の高度は使わない。事例の期間の平均。
使い方(2_kanto_front/scripts から): PYTHONPATH=. python3 ../../archive/4_condition_tests/scripts/kanto_wind_turning_test.py ../data <kanto_synoptic_features_test.py の出力> <blind_chart.csv>"""
import sys
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
from kanto_profile_runs import flags
D, FN, BL = sys.argv[1:4]; X = pd.read_csv(FN, index_col=0, parse_dates=['start', 'end']); P = pd.read_csv(f'{D}/profile_hourly.csv.gz', index_col=0, parse_dates=True); f = flags(D); X['cu'] = [f.cu[a:b].mean() for a, b in zip(X.start, X.end)]; X['nc'] = X['気圧 新潟−銚子']
def turn(st, lo, hi, base=None):
    Z = np.arange(lo, hi + 1, 300); U, V = (P[[f'{st}_{c}{z}' for z in Z]].values for c in 'uv'); a = np.where(np.hypot(U, V) >= 2, np.degrees(np.arctan2(-U, -V)) % 360, np.nan); out = np.full(len(P), np.nan)
    for i in range(len(P)):
        k = np.isfinite(a[i])
        if base is not None: k &= Z > base[i]
        q = a[i, k]
        if len(q) >= 3: out[i] = (((np.diff(q) + 180) % 360) - 180).sum()
    return pd.Series(out, P.index)
F = {}
for st, n in (('kum', '熊谷'), ('kat', '勝浦')):
    for lo, hi in ((300, 1500), (300, 3000), (900, 2100), (900, 3000), (1500, 3000), (2100, 4500), (300, 4500)): F[f'{n} {lo}〜{hi}'] = turn(st, lo, hi)
F['熊谷 寒気の層の上〜3000'] = turn('kum', 300, 3000, np.nan_to_num(f.dep.values, nan=0)); F['熊谷 寒気の層の上〜4500'] = turn('kum', 300, 4500, np.nan_to_num(f.dep.values, nan=0))
for n, s in F.items(): X[n] = [s[a:b].mean() for a, b in zip(X.start, X.end)]
s, l, c = X.truth == '総観', (X.truth == '局地') & ~X.cadx, X.cadx & X.truth.isin(['局地', '局地?']) | (X.cadx & X.now); B = pd.read_csv(BL).set_index('event'); X['near'] = (B['read'] == '前線が関東付近').reindex(X.index)
def auc(a, b):
    a, b = a.dropna(), b.dropna(); u = mannwhitneyu(a, b); return round(u.statistic / len(a) / len(b), 2), round(u.pvalue, 3)
print('層 | AUC(総観 vs 局地) p | 旧だけ | 新だけ | 中央値 総観 局地 CAD | 数 | 伏せて読んだ22: 前線近い vs 遠い AUC p')
for n in F:
    o, w = X.src == '旧', X.src == '新'; print(n, '|', *auc(X[s][n], X[l][n]), '|', auc(X[s & o][n], X[l & o][n])[0], '|', auc(X[s & w][n], X[l & w][n])[0], '|', *[round(X[m][n].median()) for m in (s, l, c)], '|', X[s][n].notna().sum(), X[l][n].notna().sum(), X[c][n].notna().sum(), '|', *auc(X[X.near == True][n], X[X.near == False][n]))
X.to_csv(FN.replace('.csv', '_turn.csv')); pd.options.display.width = 250
print(X[X.truth.isin(['総観', '局地'])].sort_values(['truth', '熊谷 900〜3000'])[['start', 'truth', 'src', 'cadx', 'nc', 'cu', '熊谷 300〜3000', '熊谷 900〜3000', '熊谷 寒気の層の上〜3000', '勝浦 300〜3000', '勝浦 900〜3000']].round(1).to_string())
