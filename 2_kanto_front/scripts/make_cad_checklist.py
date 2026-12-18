"""等圧線の条件で選んだ CAD の候補20事例(と、上空の風の候補で外れた6事例)を、天気図で確かめるための一覧表(Excel)を作る。

各事例について、期間、見るべき天気図の時刻(3・9・15・21時 JST)、ビューアの番号、自動で求めた値(地衡風の向きと強さ、
銚子の平均風速、水戸の北風の層の厚さ)を並べ、天気図で見たことを書き込む欄を付ける。
使い方: python3 make_cad_checklist.py <data> <出力xlsx>
"""
import sys
import numpy as np, pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.utils import get_column_letter

D, OUT = sys.argv[1:3]
E = pd.read_csv(f'{D}/cad_isobar_events.csv', parse_dates=['start', 'end'])
E['cand_wp'] = E.cand_wp.astype(bool); E['cad'] = E.cad.astype(bool)
sel = E[E.cad].copy(); sel['grp'] = '選んだ'; sel['vid'] = range(930, 930 + len(sel))
out = E[E.cand_wp & ~E.cad].copy(); out['grp'] = '外れた(比較用)'; out['vid'] = None
T = pd.concat([sel, out])
RIDGE = ['あり', 'なし', '判断できない']
PAT = ['南岸低気圧', '日本海低気圧', '二つ玉低気圧', '移動性高気圧', '北高型(高気圧が北に張り出す)', '冬型', '前線の通過', 'その他']
DIRS = ['北', '北東', '東', '南東', '南', '南西', '西', '北西']


def charts(a, b):
    t0 = a.floor('h')
    while t0.hour % 6 != 3: t0 -= pd.Timedelta(hours=1)
    t1 = b.floor('h')
    while t1.hour % 6 != 3: t1 += pd.Timedelta(hours=1)
    return '、'.join(f'{t.month}/{t.day} {t.hour}時' for t in pd.date_range(t0, t1, freq='6h'))


wb = Workbook(); F = 'Arial'
hdr = PatternFill('solid', fgColor='DDE3EA'); inp = PatternFill('solid', fgColor='FFF2B3')
thin = Side(style='thin', color='BFBFBF'); box = Border(top=thin, bottom=thin, left=thin, right=thin)

u = wb.active; u.title = '使い方'
guide = [('CAD の候補を天気図で確かめるための一覧表', True),
         ('対象: 南北向きの線の事例(124)のうち、事例の間の平均の地衡風が北東で 14.8 m/s 以上(11〜3月の上位10%)の20事例(「選んだ」)。', False),
         ('比較用に、上空の風の条件では CAD の候補だったが、等圧線の条件では外れた6事例(「外れた」)も入れた。気圧傾度が少し弱い日。', False),
         ('時刻はすべて日本時間(JST)。ビューアの番号は「関東の局地前線 事例ビューア」の No(分類「CAD の候補(等圧線)」)。外れた6事例はビューアにない。', False),
         ('', False),
         ('記入する欄(「一覧」シートの黄色の列): 関東の気圧の尾根、気圧配置、メモ。尾根と配置はリストから選ぶ。', True),
         ('  関東の気圧の尾根: 天気図で、関東付近(山沿い)に等圧線が南へ張り出す尾根があるか。あり / なし / 判断できない', False),
         ('  気圧配置: ' + ' / '.join(PAT), False),
         ('', False),
         ('自動で入れた欄(編集不要):', True),
         ('  地衡風: 12官署の海面気圧に当てはめた平面の傾きから求めた風(等圧線に沿って吹く)。北東 = 等圧線が北東〜南西に走り、北西側(内陸)が高い。強さは気圧傾度(1 hPa/100 km ≒ 9.4 m/s)。', False),
         ('  銚子の風速: 事例の間の平均(m/s)。CAD では海側の北東風が強い。', False),
         ('  水戸の北風の層: ウィンドプロファイラで地上から続く北風の層の上端(m、事例の間の中央値)。空欄はデータなし。', False),
         ('  上空の風の候補: 銚子 6 m/s 以上で、水戸(なければ熊谷)の上空に「500 m 以上の北風の層の上に南風」が半分以上の時刻にある。', False),
         ('  天気図で確認済み: これまでに天気図で CAD らしいと見た4日(2016-01-18、2018-03-21、2023-02-10、2024-02-05)。', False)]
for i, (t, b) in enumerate(guide, 1): u.cell(i, 1, t).font = Font(name=F, bold=b, size=12 if i == 1 else 10)
u.column_dimensions['A'].width = 140

s = wb.create_sheet('一覧')
H = [('区分', 13), ('ビューアの No', 9), ('開始(JST)', 17), ('終了(JST)', 17), ('継続(時間)', 8), ('見る天気図(JST)', 30),
     ('地衡風の向き', 8), ('地衡風の強さ(m/s)', 10), ('銚子の風速(m/s)', 9), ('水戸の北風の層(m)', 10), ('上空の風の候補', 9),
     ('天気図で確認済み', 9), ('関東の気圧の尾根', 14), ('気圧配置', 22), ('メモ', 50)]
for j, (h, w) in enumerate(H, 1):
    c = s.cell(1, j, h); c.font = Font(name=F, bold=True, size=10); c.fill = hdr; c.border = box
    c.alignment = Alignment(wrap_text=True, vertical='center', horizontal='center'); s.column_dimensions[get_column_letter(j)].width = w
s.row_dimensions[1].height = 42
for i, r in enumerate(T.itertuples(), 2):
    vals = [r.grp, r.vid, r.start.to_pydatetime(), r.end.to_pydatetime(), int(r.dur), charts(r.start, r.end),
            DIRS[int(((r.gd + 22.5) % 360) // 45)], float(r.gs), float(r.choshi), None if pd.isna(r.mito) else float(r.mito),
            'はい' if r.cand_wp else 'いいえ', 'はい' if r.cad_day else '', None, None, None]
    for j, v in enumerate(vals, 1):
        c = s.cell(i, j, v); c.font = Font(name=F, size=10); c.border = box; c.alignment = Alignment(wrap_text=j in (6, 15), vertical='top')
        if j in (3, 4): c.number_format = 'yyyy-mm-dd hh:mm'
        if j in (8, 9): c.number_format = '0.0'
        if j == 10: c.number_format = '0'
        if j >= 13: c.fill = inp
n = len(T) + 1
d1 = DataValidation(type='list', formula1='"' + ','.join(RIDGE) + '"', allow_blank=True); d1.add(f'M2:M{n}')
d2 = DataValidation(type='list', formula1='"' + ','.join(PAT) + '"', allow_blank=True); d2.add(f'N2:N{n}')
s.add_data_validation(d1); s.add_data_validation(d2); s.freeze_panes = 'C2'; s.auto_filter.ref = f'A1:O{n}'

g = wb.create_sheet('集計')
for j, h in enumerate(['関東の気圧の尾根', '選んだ(20)', '外れた(6)'], 1): g.cell(1, j, h).font = Font(name=F, bold=True)
for i, k in enumerate(RIDGE + ['未記入'], 2):
    g.cell(i, 1, k).font = Font(name=F); crit = '""' if k == '未記入' else f'$A{i}'
    for j, grp in ((2, '選んだ'), (3, '外れた(比較用)')):
        g.cell(i, j, f'=COUNTIFS(一覧!$M$2:$M${n},{crit},一覧!$A$2:$A${n},"{grp}")').font = Font(name=F)
r0 = len(RIDGE) + 4
for j, h in enumerate(['気圧配置', '選んだ(20)', '外れた(6)'], 1): g.cell(r0, j, h).font = Font(name=F, bold=True)
for i, k in enumerate(PAT + ['未記入'], r0 + 1):
    g.cell(i, 1, k).font = Font(name=F); crit = '""' if k == '未記入' else f'$A{i}'
    for j, grp in ((2, '選んだ'), (3, '外れた(比較用)')):
        g.cell(i, j, f'=COUNTIFS(一覧!$N$2:$N${n},{crit},一覧!$A$2:$A${n},"{grp}")').font = Font(name=F)
g.column_dimensions['A'].width = 30
for col in 'BC': g.column_dimensions[col].width = 11
wb.active = 1; wb.save(OUT); print(OUT, len(sel), len(out))
