"""関東地方の時別値(ダウンロードツールの出力ZIP)の読み込み。

入力: 関東地方の時別値.zip の中の月別CSV(1990-01〜2025-12、432ファイル)
  - UTF-8(BOM付き)。0行目=ダウンロード時刻、1行目=空行、2行目=地点名、3行目=要素名、
    4行目=「風向」ラベル、5行目=品質情報/均質番号のラベル、6行目以降=データ。
  - 1地点あたり8列:  気温, 気温の品質, 気温の均質番号, 風速, 風速の品質, 風向, 風向の品質, 風向の均質番号
  - 時刻は 'YYYY/M/D H:MM:SS'(JST、その時刻の「終わり」の観測値)。各月の最終行は翌月1日0:00。
  - 風向は16方位の日本語名(北, 北北東, ...)。静穏(風速 0.2 m/s 以下)は空欄(NaN)になる。calm() で、静穏の風速を 0.0 にそろえる
    (2027-01-02 から。それまでは 0.1・0.2 m/s のまま残り、風の成分を「風速が 0 のときだけ 0」と計算するスクリプトで、風の観測なしの扱いになっていた)。
品質情報(実データで確認): 8=正常(値あり)。0・1・空=欠測(値なし)。5=値ありだが準正常(そのまま使う)。

出力: 地点名→DataFrame(index=時刻JST, 列 temp, ws, wd(度, 北=0 時計回り, 風の吹いてくる向き))。
    load_hourly(zip_path, cache=None) を使う。cache にパスを渡すとpickleに保存して2回目以降は速い。
使い方: python3 kanto_hourly_load.py <zip> <cache.pkl>   (点検の表示)
       python3 kanto_hourly_load.py --calm <前の cache.pkl> <新しい cache.pkl>   (作り直さずに、静穏だけを直す)
"""
import sys, io, csv, zipfile, pickle, os
import numpy as np, pandas as pd

DIR16 = ['北','北北東','北東','東北東','東','東南東','南東','南南東','南','南南西','南西','西南西','西','西北西','北西','北北西']
DIR2DEG = {n: i * 22.5 for i, n in enumerate(DIR16)}


def _num(x):
    """数値文字列→float。空欄・非数は NaN。"""
    try:
        return float(x)
    except ValueError:
        return np.nan


CALM = 0.2   # m/s。気象庁の静穏の上限


def calm(A):
    """静穏(風速 CALM 以下で風向がない)の風速を 0.0 にする。A を直接書きかえる"""
    for d in A.values(): d.loc[(d.ws <= CALM) & d.wd.isna(), 'ws'] = 0.0
    return A


def load_hourly(zip_path, cache=None):
    if cache and os.path.exists(cache):
        return pickle.load(open(cache, 'rb'))
    z = zipfile.ZipFile(zip_path)
    parts = {}          # 地点名 -> [DataFrame, ...]
    for name in sorted(n for n in z.namelist() if n.endswith('.csv')):
        R = list(csv.reader(io.StringIO(z.read(name).decode('utf-8-sig'))))
        D = R[6:]
        if not D:
            continue
        t = pd.to_datetime([r[0] for r in D], format='%Y/%m/%d %H:%M:%S')
        for k, st in enumerate(R[2][1::8]):
            b = 1 + 8 * k
            T = np.array([_num(r[b]) for r in D])
            ws = np.array([_num(r[b + 3]) for r in D])
            wd = np.array([DIR2DEG.get(r[b + 5], np.nan) for r in D])
            # 品質が 8 でも 5 でもない(0, 1, 空)は値があっても使わない(念のため)
            qT = np.array([r[b + 1] for r in D]); qW = np.array([r[b + 4] for r in D]); qD = np.array([r[b + 6] for r in D])
            T[~np.isin(qT, ['8', '5'])] = np.nan
            ws[~np.isin(qW, ['8', '5'])] = np.nan
            wd[~np.isin(qD, ['8', '5'])] = np.nan
            parts.setdefault(st, []).append(pd.DataFrame({'temp': T, 'ws': ws, 'wd': wd}, index=t))
    out = {}
    for st, L in parts.items():
        d = pd.concat(L)
        d = d[~d.index.duplicated(keep='first')].sort_index()   # 月境界の重複(翌月1日0:00)を除く
        out[st] = d
    calm(out)
    if cache:
        pickle.dump(out, open(cache, 'wb'))
    return out


if __name__ == '__main__':
    if sys.argv[1] == '--calm': pickle.dump(calm(pickle.load(open(sys.argv[2], 'rb'))), open(sys.argv[3], 'wb')); sys.exit()
    A = load_hourly(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    print(len(A), '地点')
    for st, d in A.items():
        print(f"{st:<10} {d.index.min():%Y-%m-%d %H} 〜 {d.index.max():%Y-%m-%d %H}  行{len(d):>6}  気温欠測{d.temp.isna().mean()*100:5.1f}%  風速欠測{d.ws.isna().mean()*100:5.1f}%  風向欠測{d.wd.isna().mean()*100:5.1f}%")
