"""関東の地点の10分値(2023/24冬、11/1〜3/31)を読み込む。

CSVは2種類の形がある(アメダス 49地点、気象台 12地点)。どちらも、10分ごとの値に直す。
  - 時刻は「その10分間の終わり」(例: 00:10 = 00:00〜00:10)。日本時間。
  - temp: 気温(℃)、ws: 平均風速(m/s)、wd: 平均風向(度、北=0、時計回り。静穏は NaN)、rain: 降水量(mm)
  - 値の後ろに付く記号(「)」準正常値、「]」資料不足値)は、記号を外して値を使う。「///」「×」「--」や空欄は欠測(NaN)。
    降水量の「--」は「降水の観測なし(0)」の意味なので 0 にする。
  - 南鳥島は関東の外なので読み込まない。
使い方: load_10min(<ZIP>) → {地点名: DataFrame}。python3 kanto_10min_load.py <ZIP> <出力.pkl> で、まとめて pickle に保存する。
"""
import io, re, sys, zipfile, pickle
import numpy as np, pandas as pd

DIR16 = ['北', '北北東', '北東', '東北東', '東', '東南東', '南東', '南南東', '南', '南南西', '南西', '西南西', '西', '西北西', '北西', '北北西']
DEG = {k: i * 22.5 for i, k in enumerate(DIR16)}
SKIP = {'南鳥島'}


def num(s):
    return pd.to_numeric(s.astype(str).str.replace(r'[\)\]\s]', '', regex=True), errors='coerce')


def load_10min(path):
    z = zipfile.ZipFile(path); out = {}
    for n in sorted(i.filename for i in z.infolist() if not i.is_dir()):
        st = n.split('/')[-1].replace('_10分値.csv', '')
        if st in SKIP: continue
        d = pd.read_csv(io.BytesIO(z.read(n)), encoding='utf-8-sig', header=None, skiprows=1, dtype=str, keep_default_na=False)
        head = z.read(n).decode('utf-8-sig').splitlines()[0]
        if '気圧' in head:      # 気象台: 時刻, 現地気圧, 海面気圧, 降水量, 気温, 湿度, 平均風速, 平均風向, 最大瞬間風速, その風向, 日照
            c = dict(t=0, rain=3, temp=4, ws=6, wd=7)
        else:                   # アメダス: 時刻, 降水量, 気温, 湿度, 平均風速, 平均風向, 最大瞬間風速, その風向, 日照
            c = dict(t=0, rain=1, temp=2, ws=4, wd=5)
        t = pd.to_datetime(d[c['t']], format='%Y/%m/%d %H:%M')
        wd = d[c['wd']].str.replace(r'[\)\]\s]', '', regex=True).map(DEG)
        rain = d[c['rain']].str.strip()
        df = pd.DataFrame({'temp': num(d[c['temp']]).values, 'ws': num(d[c['ws']]).values, 'wd': wd.values,
                           'rain': np.where(rain == '--', 0.0, num(d[c['rain']]))}, index=t)
        df = df[~df.index.duplicated()].sort_index()
        out[st] = df
    return out


if __name__ == '__main__':
    A = load_10min(sys.argv[1]); pickle.dump(A, open(sys.argv[2], 'wb'))
    full = pd.date_range('2023-11-01 00:10', '2024-04-01 00:00', freq='10min')
    rows = [(k, len(v), v.index.min(), v.index.max(), round(100 - v.temp.reindex(full).notna().mean() * 100, 2),
             round(100 - v.ws.reindex(full).notna().mean() * 100, 2), round(v.temp.mean(), 1)) for k, v in A.items()]
    pd.options.display.width = 200; pd.options.display.max_rows = 100
    print(pd.DataFrame(rows, columns=['地点', '行数', '最初', '最後', '気温の欠測%', '風速の欠測%', '平均気温']).to_string(index=False))
