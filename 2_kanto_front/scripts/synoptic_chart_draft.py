"""助言④(総観規模の前線を天気図で確かめる)の下書きを作る。決め方(天気図は12時間おき):
  総観規模の前線 … 続けて2枚の天気図で前線が関東から50 km以内にあり、期間中の天気図で、検出した線と天気図の前線の位置の差(中央値)が60 km以下
  影響を受けた   … 上以外で、期間中か直後の天気図の前線が関東から200 km以内
  局地前線だけ   … それ以外
目視(40事例。Claude が天気図を見て判断)と比べ、一覧表 data/synoptic_draft47.xlsx と、全事例の data/synoptic_draft_all.csv を書く。
使い方: python3 synoptic_chart_draft.py <data>
"""
import sys
import numpy as np, pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation
D = sys.argv[1]; S, E, L = '総観規模の前線', '総観規模の前線の影響を受けた局地前線', '局地前線だけ'
c = pd.read_csv(f'{D}/synoptic_clues.csv', parse_dates=['start', 'end']).set_index('event')
X = pd.read_csv(f'{D}/synoptic_chart_distance.csv', parse_dates=['jst']); M = pd.read_csv(f'{D}/synoptic_chart_match.csv', parse_dates=['jst'])
X = X[X.chart.notna()].merge(M[['event', 'jst', 'gap']], on=['event', 'jst'], how='left')
V = {}   # 目視: 判定, 種類, 見えたこと
for k in ((S, '複数', {21: '3/20 21時も3/21 9時も、寒冷前線と停滞前線が関東の上', 32: '3/5 21時も3/6 9時も、寒冷前線が関東の上。9時は東海に低気圧', 119: '1/8 21時は温暖前線、1/9 9時は寒冷前線が関東の上', 128: '3/5 9時は停滞前線、21時は低気圧と寒冷前線が関東の上',
                      30: '2/6 21時は停滞前線、2/7 9時は寒冷前線が関東の上', 42: '12/15 9時は温暖前線、21時は寒冷前線が関東の上', 78: '3/13 21時に低気圧と寒冷前線が関東の上。9時は前線が北と西', 92: '2/22 21時は温暖前線、2/23 9時は寒冷前線が関東の上', 144: '12/2 9時は温暖前線、21時は寒冷前線が関東の上'}),
          (S, '寒冷前線', {95: '11/9 9時も21時も、寒冷前線が関東の上'}),
          (E, '寒冷前線', {2: '1/4 21時は低気圧が西、1/5 9時は寒冷前線が関東のすぐ東へ抜けた', 3: '寒冷前線は1/20 21時に日本海、1/21 9時に関東の上', 10: '寒冷前線が3/16 9時に関東の南東の端', 18: '低気圧が関東を通り、2/18 9時(終わった直後)に関東のすぐ東', 27: '低気圧が関東の南を通り、12/3 21時は寒冷前線がすぐ東の海上', 83: '寒冷前線が11/29 9時に関東の北西の端、21時には南東の海上', 89: '寒冷前線が12/20 21時に関東の上。6時間の短い事例で、線は前線そのものかもしれない', 105: '寒冷前線が12/22 21時に関東の西の端、12/23 9時は東の海上', 106: '寒冷前線が12/27 9時に関東の上', 112: '寒冷前線が2/23 9時に東海、21時に関東のすぐ東', 135: '寒冷前線が1/15 21時に関東の北西の端', 136: '2/3 21時は温暖前線が北、2/4 9時(終わった直後)は寒冷前線が関東の上', 140: '寒冷前線は11/13 21時に日本海、11/14 9時に関東の上', 146: '寒冷前線の端が12/31 9時に関東の北、別の前線が南東の海上', 170: '寒冷前線は11/30 21時に近畿、12/1 9時に関東の上'}),
          (E, '温暖前線', {130: '低気圧が南岸を東へ。3/21 21時は温暖前線が関東の南(CAD と重なる事例)'}),
          (E, '複数', {63: '低気圧が12/10 9時に東海、温暖前線が関東の南の端', 98: '12/11 9時は温暖前線が関東の上、寒冷前線が東海', 109: '1/29 21時は温暖前線、1/30 9時は寒冷前線が関東の南の端。線は前線より約120 km北', 147: '温暖前線が1/28 21時に南の海上、1/29 9時は低気圧と寒冷前線が関東の東の端(CAD と重なる事例)', 158: '12/30 9時に低気圧と前線が関東の上'}),
          (L, 'なし', {23: '前線なし。低気圧は南東の海上', 54: '前線なし。低気圧は南東の海上で、前線は11/16 9時に遠い海上', 61: '前線も低気圧も近くにない', 64: '前線は描かれていないが、気圧の谷と低気圧が日本海から東北へ通った', 84: '寒冷前線は始まる前に南東の海上へ抜けた', 100: '低気圧と前線は始まる前に東へ抜けた', 102: '高気圧に覆われている', 169: '高気圧に覆われている', 175: '前線は遠い南東の海上。日本海に低気圧'})):
    for e, t in k[2].items(): V[e] = (k[0], k[1], t)
R = []
for e, x in X.groupby('event'):
    x = x.sort_values('jst'); n = x.near.fillna(9999).values; du = x.during.values; g = x.gap[x.during].min(); st = c.start[e]
    if any((n[i] <= 50) and (n[i + 1] <= 50) for i in range(len(n) - 1)) and g <= 60: j = S
    elif (n[x.jst.values >= np.datetime64(st)] <= 200).any(): j = E
    else: j = L
    m = n[x.jst.values >= np.datetime64(st)]; R.append(dict(event=e, start=st, end=c.end[e], n_clues=c.n_clues[e], auto=j, near=m.min() if len(m) and m.min() < 9999 else np.nan, gap=g, seen=V.get(e, ('',))[0]))
R = pd.DataFrame(R); R.to_csv(f'{D}/synoptic_draft_all.csv', index=False)
q = R[R.seen != '']; print('目視と規則の一致', (q.auto == q.seen).sum(), '/', len(q)); print(q[q.auto != q.seen].to_string())
print(pd.crosstab(R.n_clues, R.auto, margins=True)); print('天気図なし', c.index.difference(R.event).size)
r = R.set_index('event'); wb = Workbook(); w = wb.active; w.title = '下書き47事例'
w.append(['総観規模の前線の下書き(手がかり2個以上の41事例と、規則で「総観規模の前線」になった6事例)。判定は Claude の下書き。違うと思うものだけ、黄色の列に正しい判定を選んでください。']); w.append(['天気図のない7事例は、気象庁の「日々の天気図」で確かめて黄色の列に書いてください。距離は天気図の前線の色から測った値(km)。'])
H = ['No', '開始(JST)', '終了(JST)', '判定(下書き)', '前線の種類(下書き)', '天気図で見えたこと', '関東と前線の距離(km)', '検出した線と前線の差(km)', 'あなたの判定(違うときだけ)', 'メモ']; w.append(H)
z = {S: 0, E: 1, L: 2, '天気図なし': 3}; T = [(e, *(V.get(e, ('天気図なし', '', '2022年10月以降は、手元に天気図がない')))) for e in c.index if c.n_clues[e] >= 2 or e in V]
for e, j, k, t in sorted(T, key=lambda a: (z[a[1]], a[0])):
    f = lambda v: '' if e not in r.index or pd.isna(v) else int(v)
    w.append([e, c.start[e].to_pydatetime(), c.end[e].to_pydatetime(), j, k, t, f(r.near.get(e)), f(r.gap.get(e)), '', ''])
bd = Border(*[Side(style='thin', color='C9CED8')] * 4); col = {S: 'F6D5C8', E: 'FBEBD0', L: 'DCE9DC', '天気図なし': 'E8E8EC'}
for i, row in enumerate(w.iter_rows(min_row=3), 3):
    for q in row:
        q.font = Font(name='Arial', size=11, bold=i == 3, color='FFFFFF' if i == 3 else '000000'); q.alignment = Alignment(wrap_text=True, vertical='center', horizontal='center' if q.column in (1, 7, 8) else 'left'); q.border = bd
        if i == 3: q.fill = PatternFill('solid', fgColor='13213C')
        elif q.column == 4: q.fill = PatternFill('solid', fgColor=col[q.value])
        elif q.column in (9, 10): q.fill = PatternFill('solid', fgColor='FFF6BF')
        if i > 3 and q.column in (2, 3): q.number_format = 'yyyy/m/d h"時"'
for a, b in zip('ABCDEFGHIJ', (6, 17, 17, 24, 13, 52, 13, 14, 24, 24)): w.column_dimensions[a].width = b
for i in (1, 2): w.cell(i, 1).font = Font(name='Arial', size=11)
dv = DataValidation(type='list', formula1=f'"{L},{E},{S},判断できない"', allow_blank=True); w.add_data_validation(dv); dv.add(f'I4:I{w.max_row}'); w.freeze_panes = 'B4'; w.row_dimensions[3].height = 34
w.page_setup.orientation = 'landscape'; w.page_setup.fitToWidth = 1; w.page_setup.fitToHeight = 0; w.sheet_properties.pageSetUpPr.fitToPage = True
wb.save(f'{D}/synoptic_draft47.xlsx'); print(len(T), pd.Series([a[1] for a in T]).value_counts().to_dict())
