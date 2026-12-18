"""気象官署の海面気圧(時別値)の ZIP を、1つの CSV(日本時、地点ごとの列)にまとめる。

入力: 気象庁「過去の気象データ・ダウンロード」の時別値の CSV を月ごとに入れた ZIP(UTF-8、1行目にダウンロードの時刻、
      3行目に地点名、4行目に要素名、5行目に「品質情報・均質番号」、6行目からデータ)。各地点 3列(値・品質情報・均質番号)。
品質情報: 8 = 正常、5 = 準正常(統計に使ってよい)。それ以外(資料不足・欠測など)は空にする。
時刻: 日本時。「24時」はファイルでは翌日の 0:00:00 と書かれている(そのまま使う)。
出力: CSV(gzip)。列 = time、地点名(14地点)。値は hPa。
使い方: python3 slp_load.py <出力.csv.gz> <ZIP>
"""
import sys, io, zipfile
import pandas as pd

out, zp = sys.argv[1:3]
z = zipfile.ZipFile(zp); frames = []
for name in sorted(z.namelist()):
    if not name.endswith('.csv'): continue
    L = z.read(name).decode('utf-8-sig').splitlines()
    st = L[2].split(',')[1::3]
    d = pd.read_csv(io.StringIO('\n'.join(L[5:])), header=None)
    t = pd.to_datetime(d[0], format='%Y/%m/%d %H:%M:%S')
    cols = {}
    for k, s in enumerate(st):
        v, q = pd.to_numeric(d[1 + 3 * k], errors='coerce'), pd.to_numeric(d[2 + 3 * k], errors='coerce')
        cols[s] = v.where(q.isin([5, 8]))
    frames.append(pd.DataFrame(cols).assign(time=t))
P = pd.concat(frames).drop_duplicates('time').sort_values('time').set_index('time')
P.to_csv(out, compression='gzip', float_format='%.1f')
print(len(P), P.index.min(), P.index.max()); print((P.notna().mean() * 100).round(1).to_string())
