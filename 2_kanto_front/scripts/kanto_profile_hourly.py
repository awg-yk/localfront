"""11〜3月の毎時の、勝浦の上空の風・熊谷の地上の風・熊谷の上空の風を1つの表にする(局地前線の「上下の風の形」を数値にするため)。
上空 = ウィンドプロファイラの、毎正時の前後30分の平均(品質がよい値 qc = 128 だけ)。高さは約300 mごとの層(z = 300, 600, ... 4500 m)。地上 = 熊谷のアメダス。成分は u(東向き)・v(北向き、南風が正)、m/s。
出力: <data>/profile_hourly.csv.gz   使い方: python3 kanto_profile_hourly.py <hourly.pkl> <data>
"""
import sys, glob, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd


def rd(f):
    w = pd.read_csv(f, usecols=['time', 'station', 'height_m', 'u', 'v', 'qc']); w = w[(w.qc == 128) & w.station.isin(['kumagaya', 'katsuura']) & (w.height_m < 4650)]
    t = pd.to_datetime(w.time); w = w.assign(h=t.dt.round('h'), z=(w.height_m / 300).round().astype(int) * 300)
    return w.groupby(['h', 'station', 'z'])[['u', 'v']].mean()


def table(a, files, i):
    """a = 熊谷のアメダス、files = プロファイラの年ごとのファイル、i = 出力する時刻"""
    with Pool(4) as p: P = pd.concat(p.map(rd, files, chunksize=1)).groupby(level=[0, 1, 2]).mean()
    T = P.unstack([1, 2]); T.columns = [f'{"kat" if s == "katsuura" else "kum"}_{c}{z}' for c, s, z in T.columns]
    a = a[~a.index.duplicated()]; o = np.radians(a.wd); g = pd.DataFrame(dict(sfc_u=(-a.ws * np.sin(o)).where(a.ws != 0, 0), sfc_v=(-a.ws * np.cos(o)).where(a.ws != 0, 0), sfc_T=a.temp))
    T = g.reindex(i).join(T); T.index.name = 't'; return T.round(2)


if __name__ == '__main__':
    HP, D = sys.argv[1:3]; i = pd.date_range('2009-11-01', '2025-03-31 23:00', freq='h'); i = i[i.month.isin([11, 12, 1, 2, 3])]
    T = table(pickle.load(open(HP, 'rb'))['熊谷'], sorted(glob.glob(f'{D}/windprofiler/wp_*.csv.gz')), i); T.to_csv(f'{D}/profile_hourly.csv.gz'); print(T.shape); print(T.notna().mean().round(2).to_dict())
