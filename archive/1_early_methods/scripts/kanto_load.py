"""ダウンロードツール(観測所ファインダー/Colab)で取得した気象台等の10分値CSVの読み込み。

使い方:  from kanto_load import load_station, load_dir
    df = load_station('入力フォルダ/東京_10分値.csv')    # 1地点
    all = load_dir('入力フォルダ')                       # {地点名: DataFrame}
    all = load_zip('data/xxx.zip')                       # ZIPのまま読む

CSVの列(取得ツールの出力):
    年月日時分 / 気圧(hPa)/現地 / 気圧(hPa)/海面 / 降水量 (mm) / 気温 (℃) / 相対湿度 (％) /
    風向・風速(m/s)/平均 / 平均風向 / 風向・風速(m/s)/最大瞬間 / 平均風向(最大瞬間の風向) / 日照 時間 (分)

記号の扱い(羽田・成田のload.pyと同じ方針):
    "×"        = 欠測 -> NaN
    "--"       = 降水なし -> 降水量は 0.0 mm
    値の後の ")" = 準正常値 -> 値を使う
    値の後の "]" = 資料不足値 -> NaN(降水量・気温などで現れる)
    空欄       = NaN(日照時間は夜間空欄、海面気圧は高所で空欄)
時刻は「10分間の終わりの時刻」(JST)。最初の行は 0:10、最後の行は翌月1日の 0:00。

出力DataFrameの列(index = 時刻 JST):
    p_sta, p_sea(hPa), rain(mm/10分), temp(℃), rh(%), ws(m/s), wd(度, 風が吹いてくる向き,
    北=0・時計回り), gust(m/s), gust_wd(度), sun(分)
"""
import re, glob, os
import numpy as np, pandas as pd

# 16方位(日本語) -> 度。風が吹いてくる向き。
DIR16 = ['北', '北北東', '北東', '東北東', '東', '東南東', '南東', '南南東',
         '南', '南南西', '南西', '西南西', '西', '西北西', '北西', '北北西']
DIR2DEG = {n: i * 22.5 for i, n in enumerate(DIR16)}       # 静穏などは辞書に無い -> NaN


def _num(s, rain=False):
    """文字列の列を数値に直す。'×'や']'付きはNaN、')'付きは値を使う。降水量の'--'は0。"""
    s = s.astype(str).str.strip()
    out = pd.Series(np.nan, index=s.index)
    if rain:
        out[s.str.startswith('--')] = 0.0                  # "--" は降水なし(0 mm)
    ok = s.str.match(r'^-?\d+(\.\d+)?\s*\)?$')              # 数字(+任意で ")")
    out[ok] = pd.to_numeric(s[ok].str.replace(r'\s*\)', '', regex=True))
    # "-- ]" "5 ]" など資料不足値、"×" は上の条件に当たらずNaNのまま
    return out


def load_station(path):
    """path は CSV ファイルのパス、または読み込み可能なファイルオブジェクト。"""
    d = pd.read_csv(path, encoding='utf-8-sig', dtype=str)
    c = list(d.columns)
    t = pd.to_datetime(d[c[0]], format='%Y/%m/%d %H:%M')
    df = pd.DataFrame(index=pd.DatetimeIndex(t, name='time'))
    df['p_sta'] = _num(d[c[1]]).values
    df['p_sea'] = _num(d[c[2]]).values
    df['rain'] = _num(d[c[3]], rain=True).values
    df['temp'] = _num(d[c[4]]).values
    df['rh'] = _num(d[c[5]]).values
    df['ws'] = _num(d[c[6]]).values
    df['wd'] = d[c[7]].str.strip().map(DIR2DEG).values.astype(float)
    df['gust'] = _num(d[c[8]]).values
    df['gust_wd'] = d[c[9]].str.strip().map(DIR2DEG).values.astype(float)
    df['sun'] = _num(d[c[10]]).values
    # 風速が欠測なら風向も使えない
    df.loc[df.ws.isna(), 'wd'] = np.nan
    return df


def load_zip(zip_path):
    """ダウンロードツールが出力したZIP(中身は '<地点名>_10分値.csv')を、展開せずに読む。"""
    import zipfile, io
    out = {}
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            base = os.path.basename(info.filename)
            if base.endswith('_10分値.csv'):
                out[base.split('_')[0]] = load_station(io.BytesIO(z.read(info)))
    return out


def load_dir(folder):
    """フォルダ内の '<地点名>_10分値.csv' をすべて読む。"""
    out = {}
    for f in sorted(glob.glob(os.path.join(folder, '*_10分値.csv'))):
        out[os.path.basename(f).split('_')[0]] = load_station(f)
    return out
