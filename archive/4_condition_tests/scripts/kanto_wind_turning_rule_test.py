"""試し(2026-12-23): 熊谷の上空300〜3000 m で風向が反時計回り(寒気移流)の事例を外す条件と、新潟−銚子の気圧差の条件の比べ。
使い方: python3 kanto_wind_turning_rule_test.py <kanto_wind_turning_test.py の出力 *_turn.csv>"""
import sys
import pandas as pd
X = pd.read_csv(sys.argv[1], index_col=0, parse_dates=['start', 'end']); T, T45 = X['熊谷 300〜3000'], X['熊谷 300〜4500']; pr = (X.nc >= 1.5) & ~(X.cu < 0)
G = {'総観19': X.truth == '総観', '局地25': X.truth == '局地', '局地?7': X.truth == '局地?', 'CAD18': X.cadx & X.now, '伏せ:近い10': X.near == True, '伏せ:遠い12': X.near == False, '未確認': X.now & X.truth.isna(), '今の202': X.now}; print({k: int(v.sum()) for k, v in G.items()})
C = {'気圧差だけ': pr, '気圧差、時計回り90°以上をCADとして残す': (X.nc >= 1.5) & ~(T >= 90)}
for t in (0, -10, -20, -30, -40): C[f'回り {t}°以下'] = T <= t
for t in (-10, -20, -30, -40): C[f'回り(〜4500 m) {t}°以下'] = T45 <= t
for t in (30, 10, 0): C[f'気圧差 かつ 回り{t}°以下'] = pr & (T <= t)
C['気圧差 または 回り-30°以下'] = pr | (T <= -30); C['気圧差3以上 または 回り-30°以下'] = ((X.nc >= 3) & ~(X.cu < 0)) | (T <= -30)
print(pd.DataFrame({k: {g: int((v & m).sum()) for g, m in G.items()} for k, v in C.items()}).T.to_string())
o = C['回り -30°以下'] & X.now; print('回り-30以下で外れる今の事例', X[o][['start', 'truth', 'nc']].assign(turn=T[o]).round(1).to_string()); print('回り-20以下だけで外れる判定済みの局地', X[(T <= -20) & X.truth.isin(['局地', '局地?'])].index.tolist())
n = X[X.now]; q = n['熊谷 300〜3000']; print('CAD18 の回り', q[n.cadx].round().sort_values().tolist(), '\nCAD以外で90以上', [(e, round(v), n.truth[e]) for e, v in q[~n.cadx & (q >= 90)].items()]); print('欠測', int(q.isna().sum()))
print('250・135・187・261・133・97・5', X.loc[[250, 135, 187, 261, 133, 97, 5], ['nc', '熊谷 300〜3000']].round(1).T.to_string())
