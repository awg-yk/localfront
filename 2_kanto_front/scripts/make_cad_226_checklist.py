"""226事例から選び直した CAD の9事例を、天気図で確かめるための一覧表(Excel)を作る。

各事例に、期間、見る天気図の時刻(日本時間 9時・21時。天気図の画像は 00UTC・12UTC)、地衡風・I、
以前の判断(ユーザー)か Claude の下書きを並べ、記入欄(気圧の尾根・気圧配置・判断・メモ)を付ける。
使い方: python3 make_cad_226_checklist.py <data> <出力xlsx>
"""
import sys
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.utils import get_column_letter

D, OUT = sys.argv[1:3]
C = pd.read_csv(f'{D}/cad_events_226.csv', parse_dates=['start', 'end']); C = C[C.cad].reset_index(drop=True)
J = pd.read_csv(f'{D}/cad_226_chart_draft.csv'); J['key'] = J.start.str[:13]; J = J.set_index('key')
RIDGE = ['あり', 'なし', '判断できない']
PAT = ['南岸低気圧', '日本海低気圧', '二つ玉低気圧', '移動性高気圧', '北高型(高気圧が北に張り出す)', '冬型', '前線の通過', 'その他']
JUDGE = ['CAD', 'CADでない', '高気圧の張り出し', '判断できない']


def charts(a, b):
    t0 = a.floor('h')
    while t0.hour not in (9, 21): t0 -= pd.Timedelta(hours=1)
    t1 = b.floor('h')
    while t1.hour not in (9, 21): t1 += pd.Timedelta(hours=1)
    return '、'.join(f'{t.month}/{t.day} {t.hour}時' for t in pd.date_range(t0, t1, freq='12h'))


wb = Workbook(); F = 'Arial'
hdr = PatternFill('solid', fgColor='DDE3EA'); inp = PatternFill('solid', fgColor='FFF2B3')
thin = Side(style='thin', color='BFBFBF'); box = Border(top=thin, bottom=thin, left=thin, right=thin)
u = wb.active; u.title = '使い方'
guide = [('CAD の9事例(226事例から選び直し)を天気図で確かめるための一覧表', True),
         ('条件: 226事例のうち、事例の間の平均の地衡風が北東で 14.8 m/s 以上、かつ内陸の気圧の高まり I が 0.5 hPa 以上。', False),
         ('ビューアの No は「関東の局地前線 事例ビューア」の番号(分類「CAD(9事例)」)。時刻はすべて日本時間(JST)。', False),
         ('「以前の判断・下書き」の列: 「ユーザー」は12月18日に天気図で判断したもの。「Claude の下書き」は未確認の見立て。', False),
         ('', False),
         ('記入する欄(「一覧」シートの黄色の列): 関東の気圧の尾根、気圧配置、判断、メモ。尾根・配置・判断はリストから選ぶ。', True),
         ('  判断: ' + ' / '.join(JUDGE), False),
         ('  とくに確かめてほしいのは、Claude の下書きの5事例(No.31・43・75・143・147)。', False)]
for i, (t, b) in enumerate(guide, 1): u.cell(i, 1, t).font = Font(name=F, bold=b, size=12 if i == 1 else 10)
u.column_dimensions['A'].width = 130

s = wb.create_sheet('一覧')
H = [('ビューアの No', 9), ('開始(JST)', 17), ('終了(JST)', 17), ('継続(時間)', 8), ('見る天気図(JST)', 26),
     ('地衡風の強さ(m/s)', 10), ('地衡風の向き(°)', 9), ('内陸の高まり I(hPa)', 10), ('以前の判断・下書き', 18),
     ('下書きの気圧配置', 20), ('下書きのメモ', 50), ('関東の気圧の尾根', 12), ('気圧配置', 22), ('判断', 14), ('メモ', 40)]
for j, (h, w) in enumerate(H, 1):
    c = s.cell(1, j, h); c.font = Font(name=F, bold=True, size=10); c.fill = hdr; c.border = box
    c.alignment = Alignment(wrap_text=True, vertical='center', horizontal='center'); s.column_dimensions[get_column_letter(j)].width = w
s.row_dimensions[1].height = 42
for i, r in enumerate(C.itertuples(), 2):
    j_ = J.loc[r.start.strftime('%Y-%m-%d %H')]
    who = 'ユーザー: ' if j_.source.startswith('ユーザー') else 'Claude の下書き: '
    vals = [int(j_.no), r.start.to_pydatetime(), r.end.to_pydatetime(), int(r.dur), charts(r.start, r.end),
            float(r.gs), float(r.gd), float(r.I), who + j_.judged, j_.pattern, j_.memo, None, None, None, None]
    for j, v in enumerate(vals, 1):
        c = s.cell(i, j, v); c.font = Font(name=F, size=10); c.border = box
        c.alignment = Alignment(wrap_text=j in (5, 9, 10, 11, 15), vertical='top')
        if j in (2, 3): c.number_format = 'yyyy-mm-dd hh:mm'
        if j in (6, 8): c.number_format = '0.0' if j == 6 else '0.00'
        if j == 7: c.number_format = '0'
        if j >= 12: c.fill = inp
n = len(C) + 1
for col, L in (('L', RIDGE), ('M', PAT), ('N', JUDGE)):
    d = DataValidation(type='list', formula1='"' + ','.join(L) + '"', allow_blank=True); d.add(f'{col}2:{col}{n}'); s.add_data_validation(d)
s.freeze_panes = 'B2'
g = wb.create_sheet('集計')
g.cell(1, 1, '判断').font = Font(name=F, bold=True); g.cell(1, 2, '事例数').font = Font(name=F, bold=True)
for i, k in enumerate(JUDGE + ['未記入'], 2):
    g.cell(i, 1, k).font = Font(name=F); crit = '""' if k == '未記入' else f'$A{i}'
    g.cell(i, 2, f'=COUNTIF(一覧!$N$2:$N${n},{crit})').font = Font(name=F)
g.column_dimensions['A'].width = 20
wb.active = 1; wb.save(OUT); print(OUT, len(C))
