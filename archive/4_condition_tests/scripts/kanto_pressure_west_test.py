"""試し(2026-12-23): 新潟の海面気圧が銚子より高い事例(寒冷前線が関東の南へ抜けた形)を外す場合の比べ。CAD は、熊谷の寒気の層が北東寄りの風(層の東西の風の事例平均が負)なら残す。
使い方(2_kanto_front/scripts から): PYTHONPATH=. python3 ../../archive/4_condition_tests/scripts/kanto_pressure_west_test.py ../data <kanto_synoptic_features_test.py の出力>"""
import sys
import numpy as np, pandas as pd
from kanto_profile_runs import flags
D, FN = sys.argv[1:3]; X = pd.read_csv(FN, index_col=0, parse_dates=['start', 'end']); f = flags(D); X['cu'] = [f.cu[a:b].mean() for a, b in zip(X.start, X.end)]; X['dep'] = [f.dep[a:b].mean() for a, b in zip(X.start, X.end)]
X['nc'] = X['気圧 新潟−銚子']; X['wa'] = X['熊谷_暖気移流_下層→中層']; pd.options.display.width = 250
G = {'総観 旧': (X.truth == '総観') & (X.src == '旧'), '総観 新': (X.truth == '総観') & (X.src == '新'), '局地 旧': (X.truth == '局地') & (X.src == '旧'), '局地 新': (X.truth == '局地') & (X.src == '新'), '局地?': X.truth == '局地?', '論文CADと重なる': X.cadx & X.now, '未確認': X.now & X.truth.isna(), '今の202': X.now}
print('母数', {k: int(v.sum()) for k, v in G.items()}); print('外れる数'); rows = []
for th in (0, .5, 1, 1.5, 2, 2.5, 3):
    for nm, ex in (('CADの例外なし', False), ('寒気の層が北東なら残す', X.cu < 0)):
        o = (X.nc >= th) & ~(ex if ex is not False else pd.Series(False, X.index)); rows.append(dict(しきい値=th, 例外=nm, **{k: int((o & v).sum()) for k, v in G.items()}))
print(pd.DataFrame(rows).to_string(index=False)); o = (X.nc >= 1.5) & ~(X.cu < 0)
print('1.5で外れる 判定済み', X[o & X.truth.notna()].groupby('truth').apply(lambda d: d.index.tolist()).to_dict()); print('外れない総観', X[~o & (X.truth == '総観')][['nc', 'cu']].round(1).T.to_string()); u = X[o & G['未確認']]; print('未確認で外れる', len(u)); print(u[['start', 'end', 'nc', 'cu', 'dep', 'wa']].round(1).to_string())
