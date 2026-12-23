"""試し(2026-12-23): 天気図で確かめた判定(総観規模の前線 / 局地前線)を、観測だけの量で分けられるかを調べる。
量: 上空の風の高さによる回り方(時計回り = 暖気移流、反時計回り = 寒気移流)、終わったあとの勝浦の上空の風、海面気圧の勾配と変化、線の南北の動きなど。事例の期間の平均(後 = 終わりの3〜6時間あと)。
使い方(2_kanto_front/scripts から): PYTHONPATH=. python3 ../../archive/4_condition_tests/scripts/kanto_synoptic_features_test.py ../data <features.csv>"""
import sys
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
D, O = sys.argv[1:3]; h = pd.Timedelta('1h')
A = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']).set_index('event'); B = pd.read_csv(f'{D}/trial/event_exclusions.csv', parse_dates=['start', 'end']).set_index('event')
E = pd.concat([B, A[~A.index.isin(B.index)]]).sort_index(); E['now'] = E.index.isin(B.index[B.excluded.isna()]); E['cadx'] = E.cad
NEW = {**dict.fromkeys([72, 172, 193, 16, 98, 166, 246], '総観'), **dict.fromkeys([187, 159, 165, 222, 176, 249], '局地'), 97: '温暖前線の延長', 133: '不明', 261: '不明', 5: '違う'}
old = E.label.map(lambda s: None if not isinstance(s, str) else '総観' if '総観規模の前線' in s.split(';') else '局地' if '局地前線だけ' in s or '影響を受けた局地前線' in s else '局地?' if '局地前線に見える' in s else None)
E['truth'] = [NEW.get(i, o) for i, o in zip(E.index, old)]; E['src'] = ['新' if i in NEW else '旧' for i in E.index]
P = pd.read_csv(f'{D}/profile_hourly.csv.gz', index_col=0, parse_dates=True); S = pd.read_csv(f'{D}/slp_hourly.csv.gz', parse_dates=['time'], index_col='time').join(pd.read_csv(f'{D}/slp_hourly_surround.csv.gz', parse_dates=['time'], index_col='time'))
F = pd.DataFrame(index=P.index); S = S.reindex(P.index)
def lay(st, c, a, b): return P[[f'{st}_{c}{z}' for z in range(a, b + 1, 300)]].mean(axis=1)
for st, n in (('kat', '勝浦'), ('kum', '熊谷')):
    for nm, a, b in (('下層', 600, 1500), ('中層', 1800, 3000), ('上層', 3300, 4500)):
        u, v = lay(st, 'u', a, b), lay(st, 'v', a, b); F[f'{n}{nm}_u'], F[f'{n}{nm}_v'], F[f'{n}{nm}_風速'] = u, v, np.hypot(u, v)
    # 温度移流の符号: (u,v) の低い層→高い層の外積。時計回り(暖気移流)が正になるようにする
    for lo, hi in (('下層', '中層'), ('中層', '上層')): F[f'{n}_暖気移流_{lo}→{hi}'] = -(F[f'{n}{lo}_u'] * F[f'{n}{hi}_v'] - F[f'{n}{lo}_v'] * F[f'{n}{hi}_u'])
K = S[['熊谷', '水戸', '東京', '銚子', '前橋', '宇都宮', '千葉']].mean(axis=1)
F['気圧 関東'] = K; F['気圧 八丈島−関東'] = S.八丈島 - K; F['気圧 大島−関東'] = S.大島 - K; F['気圧 新潟−銚子'] = S.新潟 - S.銚子; F['気圧 名古屋−銚子'] = S.名古屋 - S.銚子; F['気圧 仙台−関東'] = S.仙台 - K; F['気圧 富山−仙台'] = S.富山 - S.仙台; F['気圧 浜松−関東'] = S.浜松 - K
F['気圧の谷(関東−(新潟+八丈島)/2)'] = K - (S.新潟 + S.八丈島) / 2; F['気圧 3時間変化'] = K - K.shift(3); F['気圧 6時間変化'] = K - K.shift(6); F['八丈島 6時間変化'] = S.八丈島 - S.八丈島.shift(6)
R = {}
for e, r in E.iterrows():
    m = F[r.start:r.end].mean(); q = F[r.end + 3 * h:r.end + 6 * h].mean(); p = F[r.start - 6 * h:r.start - 3 * h].mean()
    R[e] = pd.concat([m, q.add_prefix('後 ')[[f'後 {c}' for c in F if '層_' in c or '気圧' in c]], p.add_prefix('前 ')[[f'前 {c}' for c in F if '層_' in c or '気圧' in c]], (q - p).add_prefix('後−前 ')[[f'後−前 {c}' for c in F if '層_' in c]]])
R = pd.DataFrame(R).T; V = pd.read_csv(f'{D}/speed_events.csv').set_index('event'); W = pd.read_csv(f'{D}/trial/speed_events.csv').set_index('event'); V = pd.concat([W, V[~V.index.isin(W.index)]])
for c in ('net_speed', 'activity', 'mean_lat', 'dT', 'G', 'max_ret', 'max_adv'): R[c] = V[c].reindex(R.index)
X = E[['start', 'end', 'truth', 'src', 'now', 'cadx']].join(R); X.to_csv(O); T = X[X.truth.isin(['総観', '局地'])]
print(T.groupby(['truth', 'src']).size().to_dict(), 'CADと重なる局地', int(T[T.truth == '局地'].cadx.sum())); rows = []
def auc(a, b):
    a, b = a.dropna(), b.dropna(); return (np.nan, np.nan) if min(len(a), len(b)) < 5 else (lambda u: (u.statistic / len(a) / len(b), u.pvalue))(mannwhitneyu(a, b))
for c in R:
    s, l = T[T.truth == '総観'][c].astype(float), T[(T.truth == '局地') & ~T.cadx][c].astype(float); a, p = auc(s, l)
    o = T[T.src == '旧']; n = T[T.src == '新']; rows.append(dict(量=c, AUC=a, p=p, 旧=auc(o[o.truth == '総観'][c].astype(float), o[(o.truth == '局地') & ~o.cadx][c].astype(float))[0], 総観=s.median(), 局地=l.median(), 新総観=n[n.truth == '総観'][c].median(), 新局地=n[(n.truth == '局地') & ~n.cadx][c].median(), 数=f'{s.notna().sum()}/{l.notna().sum()}'))
Q = pd.DataFrame(rows); Q['d'] = (Q.AUC - .5).abs(); pd.options.display.width = 250; print(f'量の数 {len(Q)}(多いので偶然に注意。p は補正なし)'); print(Q.sort_values('d', ascending=False).drop(columns='d').head(28).round(3).to_string(index=False))
