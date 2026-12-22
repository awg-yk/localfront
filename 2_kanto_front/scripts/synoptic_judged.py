"""助言④のユーザーの判定(data/synoptic_draft47_judged.xlsx)を読み、分類を整理して data/synoptic_judged.csv に書く。
「判断できない」のうち、メモが「局地前線ではなさそう」「放射冷却」「移流が確認できない」のものは「局地前線ではない」とする。
使い方: python3 synoptic_judged.py <data>
"""
import sys, pandas as pd
D = sys.argv[1]; d = pd.read_excel(f'{D}/synoptic_draft47_judged.xlsx', header=2)
d.columns = ['event', 'start', 'end', 'draft', 'kind', 'seen', 'near', 'gap', 'user', 'memo']; d['memo'] = d.memo.fillna('')
d['label'] = d.user.fillna(d.draft); m = d.label.eq('判断できない') & d.memo.str.contains('局地前線ではな|放射冷却|確認できない'); d.loc[m, 'label'] = '局地前線ではない'
d[['event', 'start', 'end', 'draft', 'user', 'label', 'kind', 'memo']].sort_values('event').to_csv(f'{D}/synoptic_judged.csv', index=False)
for k, g in d.groupby('label'): print(k, len(g), sorted(g.event))
q = d[d.draft != '天気図なし']; print('下書きと判定が同じ', (q.draft == q.label).sum(), '/', len(q)); print(pd.crosstab(q.draft, q.label))
