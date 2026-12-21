"""前橋・銚子の現地気圧(時別値、気象庁の過去データのダウンロード)を読み、1つの表にする。
data/station_pressure_hourly.csv.gz は 2009/10〜2024/25 の11〜3月をまとめてダウンロードした zip から作った。
使い方: python3 -I station_pressure_load.py <zip> <出力 csv.gz>
"""
import sys, io, zipfile
import pandas as pd

z = zipfile.ZipFile(sys.argv[1]); out = {}
for i in z.infolist():
    if i.is_dir(): continue
    t = z.read(i).decode('utf-8-sig')
    L = t.splitlines(); name = L[2].split(',')[1]
    d = pd.read_csv(io.StringIO('\n'.join(L[5:])), header=None, usecols=[0, 1, 2], names=['time', 'p', 'q'])
    d['time'] = pd.to_datetime(d.time, format='%Y/%m/%d %H:%M:%S')
    d.loc[d.q < 8, 'p'] = None                 # 品質情報 8 = 正常値のみ使う
    out[name] = d.set_index('time').p
P = pd.DataFrame(out).sort_index()
P.to_csv(sys.argv[2]); print(P.index.min(), P.index.max(), len(P)); print(P.index.month.value_counts().sort_index().to_dict()); print(P.notna().mean().round(4).to_dict())
