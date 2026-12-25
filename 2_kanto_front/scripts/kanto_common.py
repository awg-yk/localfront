"""関東の前線解析で共通に使う関数。

load_stations(path): 地点リストCSV(観測所ファインダーの出力形式、例: data/kanto_amedas_stations_alt200.csv)を読み、
    {地点名: (緯度, 経度, 標高m)} を返す。地点名「つくば」は時別値ZIPの表記に合わせて「つくば（館野）」にする。
(もとは b96880c:archive/scripts/kanto_front_hourly.py にあった関数。整理のため、今の方法(格子法)が使う分だけをここに移した)
"""
import csv


def load_stations(path):
    S = {}
    for r in csv.DictReader(open(path, encoding='utf-8-sig')):
        n = r['地点名']; S[n if n != 'つくば' else 'つくば（館野）'] = (float(r['緯度']), float(r['経度']), float(r['標高(m)']))
    return S
