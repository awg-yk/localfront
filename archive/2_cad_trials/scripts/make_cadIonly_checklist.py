"""内陸の気圧の高まり I は 0.5 hPa 以上あるが、等圧線の条件(北東の地衡風 ≥ 14.8 m/s)を外れた18事例(ビューア No.950〜967)を、
天気図で確かめるための一覧表(Excel)を作る。CAD なのか、夜の冷え込みで内陸に冷気がたまっただけなのかを判断するためのもの。
自動で入れる値: 期間、見るべき天気図の時刻(3・9・15・21時 JST)、地衡風の向きと強さ、I、銚子と内陸の風速、内陸の冷え込み、
内陸と銚子の気温差、水戸の北風の層の厚さ。比べるために、CAD の14事例(最終の条件を満たすもの)の中央値も載せる。
使い方: python3 make_cadIonly_checklist.py <hourly.pkl> <data> <出力xlsx>
"""
import sys, pickle
import numpy as np, pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.utils import get_column_letter

PK, D, OUT = sys.argv[1:4]
A = pickle.load(open(PK, 'rb'))
H = pd.read_csv(f'{D}/slp_wide_hourly.csv', index_col=0, parse_dates=True)
C = pd.read_csv(f'{D}/cad_events_final.csv', parse_dates=['start', 'end'])
E = pd.read_csv(f'{D}/cad_isobar_events.csv', parse_dates=['start', 'end'])[['start', 'mito']]
C = C.merge(E, on='start', how='left')
C['Ix'] = [H.loc[a:b].inland.mean() for a, b in zip(C.start, C.end)]
L = pd.read_csv(f'{D}/viewer_cadIonly_list.txt', sep=' ', header=None, names=['d0', 't0', 'd1', 't1', 'vid'])
L['start'] = pd.to_datetime(L.d0 + ' ' + L.t0)
INL = ['前橋', '熊谷', '宇都宮', '秩父']


def feat(a, b):
    t = lambda n: A[n].temp.loc[a:b].mean(); w = lambda n: A[n].ws.loc[a:b].mean()
    return dict(ws_ch=w('銚子'), ws_in=np.mean([w(n) for n in INL]), dT=np.mean([t(n) for n in INL]) - t('銚子'),
                cool=np.mean([A[n].temp.loc[a] - A[n].temp.loc[a - pd.Timedelta('3h')] for n in INL]))


T = L[['start', 'vid']].merge(C, on='start')
T = pd.concat([T, pd.DataFrame([feat(a, b) for a, b in zip(T.start, T.end)])], axis=1)
R = C[C.cad_I]; R = pd.concat([R.reset_index(drop=True), pd.DataFrame([feat(a, b) for a, b in zip(R.start, R.end)])], axis=1)
RIDGE = ['あり', 'なし', '判断できない']
PAT = ['南岸低気圧', '日本海低気圧', '二つ玉低気圧', '移動性高気圧', '北高型(高気圧が北に張り出す)', '冬型', '前線の通過', '高気圧に覆われる(気圧傾度が弱い)', 'その他']
JUDGE = ['CAD', '夜の冷え込み(冷気湖)', 'その他', '判断できない']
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
f10, b10 = Font(name=F, size=10), Font(name=F, size=10, bold=True)

u = wb.active; u.title = '使い方'
guide = [('内陸の気圧の高まりだけ満たす18事例を、天気図で確かめるための一覧表', True),
         ('対象: 南北向きの線の事例(124)のうち、内陸の高まり I が 0.5 hPa 以上なのに、等圧線の条件(北東の地衡風 ≥ 14.8 m/s)を外れた18事例。', False),
         ('目的: 気圧の傾きが弱いときの CAD なのか、風の弱い夜に内陸が冷えて冷気がたまった(冷気湖)だけなのかを分ける。', False),
         ('時刻はすべて日本時間(JST)。ビューアの番号は「関東の局地前線 事例ビューア」の No(分類「内陸の気圧の高まりだけ(確認用)」)。', False),
         ('', False),
         ('記入する欄(「一覧」シートの黄色の列): 関東の気圧の尾根、気圧配置、判断、メモ。メモ以外はリストから選ぶ。', True),
         ('  関東の気圧の尾根: 天気図で、関東付近(山沿い)に等圧線が南へ張り出す尾根があるか。高気圧そのものの張り出しは「なし」にする。', False),
         ('  気圧配置: ' + ' / '.join(PAT), False),
         ('  判断: ' + ' / '.join(JUDGE), False),
         ('', False),
         ('自動で入れた欄(編集不要):', True),
         ('  地衡風: 関東12官署の海面気圧から求めた、等圧線に沿う風。北東 = 等圧線が北東〜南西に走り内陸が高い。境目 = 12 m/s 以上(CAD の条件 14.8 m/s に近い)。', False),
         ('  I: 関東の外の21官署で決めた広い範囲の気圧の面より、前橋・熊谷・宇都宮・秩父が平均で何 hPa 高いか(事例の間の平均)。', False),
         ('  内陸 = 前橋・熊谷・宇都宮・秩父の平均。内陸の冷え込み = 事例の始まりの気温 − その3時間前の気温(マイナスほど冷え込んでいる)。', False),
         ('  水戸の北風の層: ウィンドプロファイラで地上から続く北風の層の上端(m、事例の間の中央値)。空欄はデータなし。', False),
         ('  冷気湖らしさの目安: 夜、銚子も内陸も風が弱い、内陸が始まる前から冷え込んでいる、地衡風が弱い。', False),
         ('  CAD らしさの目安: 北東に高気圧・南西から低気圧、銚子の北東風が強い、水戸の北風の層が厚い、関東の山沿いに尾根。', False),
         ('', False),
         ('記入の例(書き方の見本。一覧の事例ではない):', True)]
for i, (t, b) in enumerate(guide, 1): u.cell(i, 1, t).font = Font(name=F, bold=b, size=12 if i == 1 else 10)
ex_h = ['関東の気圧の尾根', '気圧配置', '判断', 'メモ']
ex_v = ['なし', '高気圧に覆われる(気圧傾度が弱い)', '夜の冷え込み(冷気湖)', '関東は高気圧の中で等圧線がまばら。内陸は静穏で明け方に向けて冷え込む']
r0 = len(guide) + 1
for j, (h, v) in enumerate(zip(ex_h, ex_v), 1):
    u.cell(r0, j, h).font = b10; u.cell(r0, j).fill = hdr; u.cell(r0, j).border = box
    u.cell(r0 + 1, j, v).font = f10; u.cell(r0 + 1, j).fill = inp; u.cell(r0 + 1, j).border = box
u.column_dimensions['A'].width = 140
for col in 'BCD': u.column_dimensions[col].width = 30

s = wb.create_sheet('一覧')
HD = [('ビューアの No', 9), ('開始(JST)', 17), ('終了(JST)', 17), ('継続(時間)', 8), ('見る天気図(JST)', 30),
      ('地衡風の向き', 8), ('地衡風の強さ(m/s)', 10), ('地衡風が境目(12 m/s 以上)', 10), ('I(hPa)', 8),
      ('銚子の風速(m/s)', 9), ('内陸の風速(m/s)', 9), ('内陸の冷え込み(℃/3時間)', 10), ('内陸 − 銚子の気温差(℃)', 10),
      ('水戸の北風の層(m)', 10), ('関東の気圧の尾根', 14), ('気圧配置', 24), ('判断', 20), ('メモ', 50)]
for j, (h, w) in enumerate(HD, 1):
    c = s.cell(1, j, h); c.font = b10; c.fill = hdr; c.border = box
    c.alignment = Alignment(wrap_text=True, vertical='center', horizontal='center'); s.column_dimensions[get_column_letter(j)].width = w
s.row_dimensions[1].height = 54
NUMF = {7: '0.0', 9: '0.00', 10: '0.0', 11: '0.0', 12: '0.0', 13: '0.0', 14: '0'}
for i, r in enumerate(T.itertuples(), 2):
    vals = [int(r.vid), r.start.to_pydatetime(), r.end.to_pydatetime(), int(r.dur), charts(r.start, r.end),
            DIRS[int(((r.gd + 22.5) % 360) // 45)], float(r.gs), 'はい' if r.gs >= 12 else '', float(round(r.Ix, 2)),
            float(r.ws_ch), float(r.ws_in), float(r.cool), float(r.dT), None if pd.isna(r.mito) else float(r.mito), None, None, None, None]
    for j, v in enumerate(vals, 1):
        c = s.cell(i, j, v); c.font = f10; c.border = box; c.alignment = Alignment(wrap_text=j in (5, 18), vertical='top')
        if j in (2, 3): c.number_format = 'yyyy-mm-dd hh:mm'
        if j in NUMF: c.number_format = NUMF[j]
        if j >= 15: c.fill = inp
n = len(T) + 1
# 比べるための CAD 14事例の中央値
rr = n + 2
s.cell(rr, 1, '参考: CAD 14事例(最終の条件を満たすもの)の中央値').font = b10
ref = {7: R.gs.median(), 9: R.I.median(), 10: R.ws_ch.median(), 11: R.ws_in.median(), 12: R.cool.median(), 13: R.dT.median(), 14: R.mito.median()}
for j, v in ref.items():
    c = s.cell(rr + 1, j, float(round(v, 2))); c.font = f10; c.number_format = NUMF[j]; c.border = box
s.cell(rr + 1, 1, 'CAD 14事例').font = f10
for col, opts in (('O', RIDGE), ('P', PAT), ('Q', JUDGE)):
    dv = DataValidation(type='list', formula1='"' + ','.join(opts) + '"', allow_blank=True); dv.add(f'{col}2:{col}{n}'); s.add_data_validation(dv)
s.freeze_panes = 'B2'; s.auto_filter.ref = f'A1:R{n}'

g = wb.create_sheet('集計')
row = 1
for title, col, opts in (('判断', 'Q', JUDGE), ('関東の気圧の尾根', 'O', RIDGE), ('気圧配置', 'P', PAT)):
    g.cell(row, 1, title).font = Font(name=F, bold=True); g.cell(row, 2, '事例数').font = Font(name=F, bold=True)
    g.cell(row, 3, 'うち地衡風が境目').font = Font(name=F, bold=True)
    for k in opts + ['未記入']:
        row += 1; g.cell(row, 1, k).font = Font(name=F); crit = '""' if k == '未記入' else f'$A{row}'
        g.cell(row, 2, f'=COUNTIFS(一覧!${col}$2:${col}${n},{crit})').font = Font(name=F)
        g.cell(row, 3, f'=COUNTIFS(一覧!${col}$2:${col}${n},{crit},一覧!$H$2:$H${n},"はい")').font = Font(name=F)
    row += 2
g.column_dimensions['A'].width = 34
for col in 'BC': g.column_dimensions[col].width = 14
wb.active = 1; wb.save(OUT); print(OUT, len(T))
