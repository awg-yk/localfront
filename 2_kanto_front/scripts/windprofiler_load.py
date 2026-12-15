"""ウィンドプロファイラ(気象庁WINDAS)のBUFR電文から、熊谷・水戸・勝浦の上空の風を取り出す。

入力: 年ごとのZIP(中身は 年/月/日/IUPCkkDDHHMM。1ファイル=1時間分の電文。GTSの見出しの後にBUFR第3版が続く)
      熊谷(47626)・水戸(47629)・勝浦(47674)は IUPC43 の電文に入っている(2003年12月で確認)。
電文の中身: 地点ごとに、10分ごとの観測(1電文に最大6回分)× 高さごとの 東西風u、南北風v、鉛直風w [m/s]、SN比、品質の符号(局地要素 025192)。
時刻: 電文の時刻はUTC。ここで日本時(JST = UTC+9)に直す。時刻は「10分平均の終わり」(004025 = -10分)。
高さ: 地点の標高からの高さ(m)。
出力: CSV(gzip圧縮)。列 = time(JST), station, height_m, u, v, w, snr, qc。MAX_HEIGHT 以下の高さだけ残す(下層の構造を見るため)。
使い方: python3 windprofiler_load.py <出力.csv.gz> <年.zip> [<年.zip> ...]
"""
import sys, zipfile
import pandas as pd
import logging
from pybufrkit.decoder import Decoder
logging.disable(logging.WARNING)   # 「Cannot find sub-centre 0」の警告(局地表を使わない旨)を電文ごとに出さない

STATIONS = {47626: 'kumagaya', 47629: 'mito', 47674: 'katsuura'}
MAX_HEIGHT = 5000


def decode_bulletin(b, dec):
    i = b.find(b'BUFR'); j = b.rfind(b'7777') + 4
    if i < 0 or j < 4: return []
    m = dec.process(b[i:j]); rows = []
    for vals in m.template_data.value.decoded_values_all_subsets:
        # 並び: 地点番号(2)、緯度、経度、標高、機器種別、時刻の繰り返し数 n、[年 月 日 時 分 時刻の意味 期間 高さの繰り返し数 k、(高さ 品質 u v w SN比)×k]×n
        st = vals[0] * 1000 + vals[1]
        if st not in STATIONS: continue
        p = 6; n = vals[p]; p += 1
        for _ in range(n):
            y, mo, d, h, mi = vals[p:p + 5]; p += 7; k = vals[p]; p += 1
            t = pd.Timestamp(year=y, month=mo, day=d, hour=h, minute=mi) + pd.Timedelta(hours=9)
            for _ in range(k):
                z, qc, u, v, w, snr = vals[p:p + 6]; p += 6
                if z is not None and z <= MAX_HEIGHT:
                    rows.append((t, STATIONS[st], z, u, v, w, snr, qc))
    return rows


if __name__ == '__main__':
    out = sys.argv[1]; dec = Decoder(); rows = []; bad = 0
    for zp in sys.argv[2:]:
        z = zipfile.ZipFile(zp)
        for name in sorted(n for n in z.namelist() if '/IUPC43' in n):
            try: rows += decode_bulletin(z.read(name), dec)
            except Exception: bad += 1
    D = pd.DataFrame(rows, columns=['time', 'station', 'height_m', 'u', 'v', 'w', 'snr', 'qc']).drop_duplicates(['time', 'station', 'height_m']).sort_values(['station', 'time', 'height_m'])
    D.to_csv(out, index=False, compression='gzip')
    print(f'{len(D)}行  地点 {D.station.value_counts().to_dict()}  期間 {D.time.min()} 〜 {D.time.max()}  読めなかった電文 {bad}')
