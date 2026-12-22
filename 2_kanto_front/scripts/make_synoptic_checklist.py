"""天気図で総観規模の前線を確かめるための一覧表(Excel)を作る。位置・速度用の明瞭な前線226事例。

各事例について、期間、見るべき天気図の時刻(3・9・15・21時 JST)、前線の平均緯度、事例の分類と、自動で分かる手がかり
(ウィンドプロファイラで北風が1.5 km以上まで届いた時刻、南の海岸3地点がすべて北風になった時刻)を並べ、判定を書き込む欄を付ける。
使い方: python3 make_synoptic_checklist.py <hourly.pkl> <データフォルダ> <出力xlsx>
"""
import sys, pickle
import numpy as np, pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.utils import get_column_letter

A = pickle.load(open(sys.argv[1], 'rb')); D, OUT = sys.argv[2], sys.argv[3]
sp = pd.read_csv(f'{D}/events_226_judged.csv', parse_dates=['start', 'end'])
ev = pd.read_csv(f'{D}/../../archive/5_top5pct_180events/data/speed_events_all.csv').set_index('event')
SC = pd.read_csv(f'{D}/synoptic_clues.csv').set_index('event')
EX = sp[sp.start.dt.strftime('%Y-%m-%d') == '2023-12-15'].iloc[0]   # 記入例にする事例(12/16 9時に寒冷前線が千葉県を通過)
LIM = ev[ev['class'] == 'stationary'].activity.max(), ev[ev['class'] == 'moving'].activity.min()
CLS = {'stationary': '停滞', 'middle': '中間', 'moving': '移動'}
JUDGE = ['局地前線だけ', '総観規模の前線の影響を受けた局地前線', '総観規模の前線', '判断できない']
KIND = ['なし', '寒冷前線', '温暖前線', '停滞前線', '閉塞前線', '複数']


def fmt(t): return f'{t.month}/{t.day} {t.hour}時'


def charts(a, b):
    """期間 a〜b を含む、3・9・15・21時の天気図の時刻(直前の1枚から直後の1枚まで)。"""
    t0 = a.floor('h')
    while t0.hour % 6 != 3: t0 -= pd.Timedelta(hours=1)
    t1 = b.floor('h')
    while t1.hour % 6 != 3: t1 += pd.Timedelta(hours=1)
    return list(pd.date_range(t0, t1, freq='6h'))


def vs(n, t):
    a = A[n]; ws, wd = a.ws.get(t, np.nan), a.wd.get(t, np.nan)
    return 0.0 if ws == 0 else -ws * np.cos(np.radians(wd))


rows = []
for r in sp.itertuples():
    e = r.event; a, b = r.start, r.end
    q = SC.loc[e]
    if q.wp_hours == 0: wpt = 'データなし'
    else:
        deep = [pd.Timestamp(x + ':00') for x in q.wp_deep_times.split(';')] if isinstance(q.wp_deep_times, str) else []
        wpt = '、'.join(fmt(t) for t in deep) if len(deep) else 'なし'
    sc = [t for t in pd.date_range(a, b + pd.Timedelta(hours=3), freq='h') if all(vs(n, t) <= -1 for n in ('館山', '勝浦', '大島'))]
    sct = fmt(sc[0]) + (f' ほか{len(sc) - 1}時間' if len(sc) > 1 else '') if sc else 'なし'
    c = ev['class'].get(e) if e in ev.index else None
    rows.append(dict(no=e, winter=f'{a.year if a.month >= 11 else a.year - 1}/{(a.year + 1 if a.month >= 11 else a.year) % 100:02d}',
                     start=a.to_pydatetime(), end=b.to_pydatetime(), dur=int((b - a) / pd.Timedelta('1h')) + 1,
                     charts='、'.join(fmt(t) for t in charts(a, b)), lat=round(float(ev['mean_lat'].get(e, np.nan)), 2) if e in ev.index else None,
                     cls=CLS.get(c, '速度なし'), act=round(float(ev['activity'].get(e)), 1) if e in ev.index else None, wp=wpt, sc=sct,
                     nclue=int(q.n_clues), rise=float(q.rise6), osh=int(q.oshima_north_h)))

wb = Workbook(); F = 'Arial'
hdr_fill = PatternFill('solid', fgColor='DDE3EA'); in_fill = PatternFill('solid', fgColor='FFF2B3')
thin = Side(style='thin', color='BFBFBF'); box = Border(top=thin, bottom=thin, left=thin, right=thin)

# 使い方
u = wb.active; u.title = '使い方'
guide = [
    ('天気図で総観規模の前線を確かめるための一覧表', True),
    ('対象: 位置・速度の解析に使う明瞭な前線226事例(11〜3月、温度傾度の上位5%・50 km以上・風の差(南風成分か東風成分)2 m/s以上・6時間以上)。', False),
    ('時刻はすべて日本時間(JST)。期間は前線ラインのあった最初と最後の時刻。', False),
    ('', False),
    ('記入する欄(「一覧」シートの黄色の列): 判定、総観規模の前線の種類、メモ。判定と種類はリストから選ぶ。', True),
    ('  判定: 局地前線だけ / 総観規模の前線の影響を受けた局地前線 / 総観規模の前線 / 判断できない', False),
    ('  総観規模の前線の種類: なし / 寒冷前線 / 温暖前線 / 停滞前線 / 閉塞前線 / 複数', False),
    ('', False),
    ('自動で入れた欄(編集不要):', True),
    ('  見る天気図: 期間を含む3・9・15・21時の天気図(直前の1枚から直後の1枚まで)。', False),
    ('  前線の平均緯度: 事例中の前線全体(海岸まで延ばした線)の平均緯度。35.8°Nより南なら平野の南部。', False),
    (f'  分類: 動きの大きさ(速度の絶対値の平均)で3等分。停滞 ≤{LIM[0]:.1f} km/h、移動 ≥{LIM[1]:.1f} km/h。速度が3時間以上求まらない事例は「速度なし」。', False),
    ('  総観規模の前線らしさの手がかり(kanto_synoptic_clues.py、synoptic_clues.md)。手がかりの数が多い事例から天気図を見ると効率がよい。', False),
    ('    A 気圧の6時間上昇: 事例の間(前後3時間を含む)に関東の平均の海面気圧が6時間で上がった最大の量。4.1 hPa 以上(11〜3月の上位5%)なら手がかりA(気圧の谷の通過)。', False),
    ('    B 大島の北風: 期間の始まり〜終了6時間後に伊豆大島が北風(南北の風 ≤ −1 m/s)だった時間。2時間以上なら手がかりB(寒気が海まで抜けた)。', False),
    ('    C プロファイラ: 熊谷か水戸で北風が地上から1455 m以上まで届いた時刻。1時間以上なら手がかりC(厚い寒気)。2009〜2025年の事例(データのない事例は「データなし」)。', False),
    ('  手がかりだけでは除外を決めない(既知の 2023-12-16 の寒冷前線の事例でも手がかりは1個)。最後は天気図で判断する。', False),
    ('  南の海岸の北風: 期間〜終了3時間後に、館山・勝浦・大島の3地点がすべて北風(南北の風 ≤ −1 m/s)になった最初の時刻(寒冷前線が南の海岸まで抜けた目安)。', False),
    ('', False),
    (f'記入例(2023/24冬の事例{EX.event}。「一覧」シートには記入していない):', True),
]
for i, (t, b) in enumerate(guide, 1):
    u.cell(i, 1, t).font = Font(name=F, bold=b, size=12 if i == 1 else 10)
ex_h = ['No', '開始', '終了', '判定', '総観規模の前線の種類', 'メモ']
ex_v = [int(EX.event), f'{EX.start:%Y-%m-%d %H:%M}', f'{EX.end:%Y-%m-%d %H:%M}', '総観規模の前線の影響を受けた局地前線', '寒冷前線',
        '夜は局地前線。12/16 9時に千葉県を寒冷前線が通過(朝に局地前線の寒気が南へ押し出された)']
r0 = len(guide) + 1
for j, (h, v) in enumerate(zip(ex_h, ex_v), 1):
    c = u.cell(r0, j, h); c.font = Font(name=F, bold=True, size=10); c.fill = hdr_fill; c.border = box
    c = u.cell(r0 + 1, j, v); c.font = Font(name=F, size=10); c.border = box
    if j >= 4: c.fill = in_fill
u.column_dimensions['A'].width = 12
for col, wdt in zip('BCDEF', [18, 18, 34, 18, 60]): u.column_dimensions[col].width = wdt

# 一覧
s = wb.create_sheet('一覧')
H = [('No', 6), ('冬', 9), ('開始(JST)', 17), ('終了(JST)', 17), ('継続(時間)', 9), ('見る天気図(JST)', 34),
     ('前線の平均緯度(°N)', 11), ('分類', 9), ('動きの大きさ(km/h)', 11), ('手がかりの数(A〜C)', 10), ('A 気圧の6時間上昇(hPa)', 11),
     ('B 大島の北風(時間)', 10), ('C プロファイラ: 北風1455 m以上', 24),
     ('南の海岸の北風', 18), ('判定', 34), ('総観規模の前線の種類', 14), ('メモ', 50)]
for j, (h, wdt) in enumerate(H, 1):
    c = s.cell(1, j, h); c.font = Font(name=F, bold=True, size=10); c.fill = hdr_fill; c.border = box
    c.alignment = Alignment(wrap_text=True, vertical='center', horizontal='center')
    s.column_dimensions[get_column_letter(j)].width = wdt
s.row_dimensions[1].height = 42
for i, r in enumerate(rows, 2):
    vals = [r['no'], r['winter'], r['start'], r['end'], r['dur'], r['charts'], r['lat'], r['cls'], r['act'], r['nclue'], r['rise'], r['osh'], r['wp'], r['sc'], None, None, None]
    for j, v in enumerate(vals, 1):
        c = s.cell(i, j, v); c.font = Font(name=F, size=10); c.border = box
        c.alignment = Alignment(wrap_text=j in (6, 13, 17), vertical='top')
        if j in (3, 4): c.number_format = 'yyyy-mm-dd hh:mm'
        if j == 7: c.number_format = '0.00'
        if j in (9, 11): c.number_format = '0.0'
        if j == 10 and v >= 2: c.font = Font(name=F, size=10, bold=True)
        if j >= 15: c.fill = in_fill
n = len(rows) + 1
dv1 = DataValidation(type='list', formula1='"' + ','.join(JUDGE) + '"', allow_blank=True); dv1.add(f'O2:O{n}')
dv2 = DataValidation(type='list', formula1='"' + ','.join(KIND) + '"', allow_blank=True); dv2.add(f'P2:P{n}')
s.add_data_validation(dv1); s.add_data_validation(dv2)
s.freeze_panes = 'C2'; s.auto_filter.ref = f'A1:Q{n}'

# 集計(記入に合わせて自動で数える)
g = wb.create_sheet('集計')
g.cell(1, 1, '判定').font = Font(name=F, bold=True); g.cell(1, 2, '全体').font = Font(name=F, bold=True)
for k, lab in enumerate(['停滞', '中間', '移動'], 3): g.cell(1, k, lab).font = Font(name=F, bold=True)
for i, j in enumerate(JUDGE + ['未記入'], 2):
    g.cell(i, 1, j).font = Font(name=F)
    crit = '""' if j == '未記入' else f'$A{i}'
    g.cell(i, 2, f'=COUNTIF(一覧!$O$2:$O${n},{crit})').font = Font(name=F)
    for k, lab in enumerate(['停滞', '中間', '移動'], 3):
        g.cell(i, k, f'=COUNTIFS(一覧!$O$2:$O${n},{crit},一覧!$H$2:$H${n},"{lab}")').font = Font(name=F)
t = len(JUDGE) + 3
g.cell(t, 1, '合計').font = Font(name=F, bold=True)
for k in range(2, 6):
    col = get_column_letter(k); g.cell(t, k, f'=SUM({col}2:{col}{t - 1})').font = Font(name=F, bold=True)
g.column_dimensions['A'].width = 36
for col in 'BCDE': g.column_dimensions[col].width = 9
wb.active = 1
wb.save(OUT); print(OUT, len(rows))
