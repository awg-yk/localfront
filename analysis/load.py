"""10分値の読み込み・整形。

羽田・成田の「10分値」zip(中身は複数のCSV)を直接読み込み、解析で使う列だけを持つ
DataFrame にして返す。

入力CSVの列(元ファイルの順):
    年月日時分, 降水量(mm), 気温(℃), 相対湿度(%), 平均風速, 平均風向,
    最大瞬間風速, 最大瞬間風向, 日照時間(min)
    - 欠測は "///"、"#" は欠測相当。
    - 値の後ろの ")" は準正常値(統計に使ってよい)なので、印だけ外して使う(例: "北北東 )")。
    - 値の後ろの "]" は資料不足値なので、**欠測として扱う**(降水・気温にのみ現れる)。
    - 相対湿度・日照は全期間欠測、最大瞬間風速は約半分が欠測なので、解析では使わない。

出力 DataFrame の列(行は10分ごとに欠けなく並ぶ):
    rain  : 降水量 (mm / 10分)
    temp  : 気温 (℃)
    ws    : 平均風速 (m/s)
    wdir  : 平均風向 (度、北=0、時計回り、風が吹いてくる向き)。静穏・欠測は NaN
"""
import zipfile, io
import numpy as np, pandas as pd

# 16方位の日本語表記 → 角度(北=0°、22.5°刻みで時計回り)の対応表
DIRS = ['北','北北東','北東','東北東','東','東南東','南東','南南東',
        '南','南南西','南西','西南西','西','西北西','北西','北北西']
DEG = {d: i*22.5 for i, d in enumerate(DIRS)}

# 元CSVの9列に付ける短い列名(順番は元ファイルのとおり)
COLS = ['t','rain','temp','rh','ws','wd','gs','gd','sun']


def _num(s):
    """文字列の列を数値に変換する。

    ")"(準正常値)が数字に付いていても、数字・小数点・マイナス以外の文字を
    取り除いてから数値化する。ただし "]"(資料不足値)が付いた値は欠測(NaN)にする。
    数値にできないもの("///" や "#" など)も NaN になる。
    """
    s = s.astype(str)
    v = pd.to_numeric(s.str.replace(r'[^0-9.\-]', '', regex=True), errors='coerce')
    return v.mask(s.str.contains(']', regex=False))


def load(zip_path):
    """zip 内の全CSVを読み込み、10分間隔で欠けのない DataFrame にして返す。"""
    frames = []
    with zipfile.ZipFile(zip_path) as z:
        # 期間ごとに分割された複数のCSVを、ファイル名順に全部読む。
        # 文字コードは UTF-8(BOM付き)。型の推定ミスを避けるため全列を文字列で読む。
        for n in sorted(z.namelist()):
            if n.endswith('.csv'):
                frames.append(pd.read_csv(io.BytesIO(z.read(n)), encoding='utf-8-sig',
                                          na_values=['///'], dtype=str))
    d = pd.concat(frames); d.columns = COLS
    d['t'] = pd.to_datetime(d['t'])
    # CSV同士で重なる行(境界の時刻)を除き、時刻を index にして時系列順に並べる
    d = d.drop_duplicates('t').set_index('t').sort_index()

    # 時刻が欠けている箇所があっても「n点前/n点後」が正しく10分単位になるよう、
    # 先頭〜末尾を10分刻みで完全に並べた枠を作り、そこに値を入れる
    out = pd.DataFrame(index=pd.date_range(d.index.min(), d.index.max(), freq='10min'))
    for c in ['rain','temp','ws']:
        out[c] = _num(d[c])   # 枠の index と時刻で揃えて代入される(無い時刻は NaN)

    # 風向: 空白と品質フラグ ")" を取り除いて16方位の名前にそろえ、角度に変換する。
    # "静穏" と "#" は対応表に無いので NaN になる(風向を使う解析から自動的に除かれる)
    w = d['wd'].astype(str).str.replace(r'[\s)]', '', regex=True)
    out['wdir'] = w.map(DEG)
    return out
