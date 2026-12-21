"""天気図での判定(ユーザーが cad_checklist.xlsx に記入したもの)と、自動の条件を比べる。

入力: <data>/cad_checklist_judged.xlsx(記入済みの一覧表)、cad_isobar_events.csv
比べる条件: 等圧線の条件(地衡風が北東で 14.8 m/s 以上 = 選んだ20事例)と、上空の風の条件(銚子 6 m/s 以上 + 水戸の上空に
  「北風の層の上に南風」= 19事例)。どちらの条件で選ぶと、天気図で「関東の気圧の尾根あり」の割合が高いか。
出力: <data>/cad_chart_labels.csv(事例ごとの判定)、cad_chart_compare.md
使い方: python3 cad_chart_compare.py <data>
"""
import sys
import numpy as np
import pandas as pd

D = sys.argv[1]
J = pd.read_excel(f'{D}/cad_checklist_judged.xlsx', sheet_name='一覧')
J = J.rename(columns={'開始(JST)': 'start', '関東の気圧の尾根': 'ridge', '気圧配置': 'pattern', 'メモ': 'memo', '区分': 'grp', 'ビューアの No': 'vid'})
E = pd.read_csv(f'{D}/cad_isobar_events.csv', parse_dates=['start'])
# ユーザーによる後からの訂正(2026-12-21)。天気図の見直し
FIX = {939: ('南岸低気圧', '期間の気圧配置を見直すと南岸低気圧'),
       947: (None, '2/10 9時: 1030 hPa の高気圧が三陸沖、1008 hPa の前線を伴う低気圧が九州。これから南岸低気圧になる形(北東に高気圧・南西から低気圧)'),
       940: (None, '気圧配置は CAD らしいが、熊谷あたりから北北西〜南南東に暖かい帯がある。天気図の見直しで CAD ではないと判断'
                   '(北東の高気圧が遠く寒気の補給なし。低気圧が抜けて冬型へ移る途中で、北西の風で西の山沿いが暖まった)')}
# CAD かどうかの最終の判断(ユーザー)。尾根の有無とは別の列にする
NOT_CAD = {940}
J['memo'] = J.memo.astype(object)
for v, (p, m) in FIX.items():
    k = J.vid == v
    if p: J.loc[k, 'pattern'] = p
    J.loc[k, 'memo'] = m
X = J[['start', 'grp', 'vid', 'ridge', 'pattern', 'memo']].merge(E[['start', 'gs', 'gd', 'choshi', 'mito', 'cand_wp', 'cad', 'cad_day']], on='start')
X['cad_judged'] = np.where(X.vid.isin(list(NOT_CAD)), 'CADでない', np.where(X.ridge == 'あり', 'CAD', 'CADでない'))
# 移動性高気圧で「尾根あり」としたものは、高気圧そのものの張り出しを見た判断(ユーザー確認)。947 は北東に高気圧・南西から低気圧の CAD の配置なので除く
X.loc[(X.ridge == 'あり') & (X.pattern == '移動性高気圧') & (X.vid != 947), 'cad_judged'] = '高気圧の張り出し'
X.loc[X.ridge == '判断できない', 'cad_judged'] = '判断できない'
X['cand_wp'] = X.cand_wp.astype(bool); X['cad'] = X.cad.astype(bool)
X.assign(start=X.start.dt.strftime('%Y-%m-%d %H')).to_csv(f'{D}/cad_chart_labels.csv', index=False)


def rate(m):
    x = X[m]; a = (x.ridge == 'あり').sum()
    return f'{a}/{len(x)}({a / len(x) * 100:.0f}%)'


M = ['# 天気図での判定と自動の条件の比較(CAD)', '',
     '天気図の判定はユーザー(2026-12-18)。「関東の気圧の尾根」があるかを、気象庁の天気図で見た。', '',
     '| 選び方 | 天気図で尾根あり |', '|---|---|',
     f'| 等圧線の条件(北東・14.8 m/s 以上、上位10%) | {rate(X.cad)} |',
     f'| 上空の風の条件 | {rate(X.cand_wp)} |',
     f'| 両方の条件 | {rate(X.cad & X.cand_wp)} |',
     f'| 等圧線の条件だけ(上空の風では外れる) | {rate(X.cad & ~X.cand_wp)} |',
     f'| 上空の風の条件だけ(等圧線では外れる。北東だが 11〜14 m/s) | {rate(~X.cad & X.cand_wp)} |', '',
     '選んだ20事例の気圧配置: ' + '、'.join(f'{k} {v}' for k, v in X[X.cad].pattern.value_counts().items()), '',
     '尾根なし・判断できないの事例(選んだ20事例のうち):', '',
     X[X.cad & (X.ridge != 'あり')][['vid', 'start', 'gs', 'choshi', 'mito', 'cand_wp', 'ridge', 'pattern']]
     .assign(start=lambda z: z.start.dt.strftime('%Y-%m-%d %H'), vid=lambda z: z.vid.astype(int)).to_string(index=False), '',
     '地衡風の強さ(m/s)の中央値: 尾根あり ' + f'{X[X.ridge == "あり"].gs.median():.1f}、なし {X[X.ridge == "なし"].gs.median():.1f}(26事例すべて)。']
open(f'{D}/cad_chart_compare.md', 'w').write('\n'.join(M)); print('\n'.join(M))
