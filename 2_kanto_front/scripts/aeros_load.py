"""大気汚染の常時監視局(AEROS、確定値)の1時間値を、局の緯度経度と合わせて1つの表にする。
元: 国立環境研究所「環境展望台」大気汚染常時監視データ https://tenbou.nies.go.jp/download/ の時間値(j??_YYYY.zip)と測定局データ(TMYYYY00??.zip)。年度ごとに実行する
時刻: 元の「01h」は 0時〜0時59分(局によって 0時30分〜1時29分)の値。出力の時刻は元の表示のまま(「24h」は翌日の0時)。使う側で「t時」と「t+1時」を平均し、正時 t をはさむ2時間の値にする。
使い方: python3 -I aeros_load.py <時間値のフォルダ> <測定局データのフォルダ> <年度> <出力.pkl>"""
import sys, io, os, glob, zipfile
import numpy as np, pandas as pd
TJ, TM, YR, OUT = sys.argv[1:5]
IT = {'TEMP': .1, 'WS': .1, 'WD': 1, 'NO2': 1, 'SPM': 1, 'OX': 1, 'NO': 1, 'SO2': 1, 'CO': .1, 'PM25': 1, 'NMHC': .01, 'CH4': .01}   # 出力の単位: ℃、m/s、ppb(NO2・OX・NO・SO2)、ppm(CO)、ppmC(NMHC・CH4)、µg/m³
LIM = {'TEMP': (-20, 45), 'WS': (0, 60), 'WD': (1, 17)}   # この範囲の外は欠測とする(-49.9 ℃ や風向 112 のような値がある)
rd = lambda b: pd.read_csv(io.BytesIO(b), encoding='cp932', dtype=str, skipinitialspace=True)
# 局の位置: その年度の測定局データになければ(2011年度の栃木・群馬、2015年度の埼玉・千葉・東京・神奈川・群馬はサイトにない。位置が空の局もある)、近い年度のもので補う
BAD_T = {'12210010': (2019,), '14212530': (2019,), '12481080': (2020,), '08302010': range(2020, 2025), '08201040': (2011,), '10449010': (2011,)}   # 気温が近くのアメダスと3 ℃以上ずれる、またはばらつきが特に大きい年度の局(気温だけ欠測とする)
m = pd.concat([rd(z.read(i)) for f in sorted(glob.glob(f'{TM}/TM*.zip'), key=lambda f: (abs(int(os.path.basename(f)[2:6]) - int(YR)), f)) for z in [zipfile.ZipFile(f)] for i in z.namelist()]); dg = lambda k: sum(pd.to_numeric(m[f'{k}_{u}']) / q for u, q in (('度', 1), ('分', 60), ('秒', 3600)))
S = pd.DataFrame(dict(name=m['測定局名'].values, lat=dg('緯度').values, lon=dg('経度').values, alt=pd.to_numeric(m['標高(m)'], errors='coerce').values, road=(m['測定局区分'] == '2').values), index=m['国環研局番'].values); S = S[S.lat.notna() & S.lon.notna()]; md = S.groupby(level=0)[['lat', 'lon']].median(); S = S[~S.index.duplicated()]; far = np.hypot((S.lat - md.lat) * 111, (S.lon - md.lon) * 90) > 10; S.loc[far, ['lat', 'lon']] = md[far]   # 全年度の中央値から10 km を超えて離れた位置は誤記とみなし、中央値に直す(町田市金森 2013〜2015年度、川島自排 2013年度)
O = {k: [] for k in IT}
for k in sorted(glob.glob(f'{TJ}/j??_{YR}.zip')):
    y = zipfile.ZipFile(k)
    for i in y.infolist():
        if not i.filename.endswith('.txt'): continue
        d = rd(y.read(i)); it = d.iloc[0, 3].strip(); it = 'SPM' if it == 'SPMB' else it
        if it not in IT: continue
        mo, da = d.iloc[:, 5].astype(int), d.iloc[:, 6].astype(int); yr = d.iloc[:, 0].astype(int) + (mo <= 3); t0 = pd.to_datetime(dict(year=yr, month=mo, day=da), errors='coerce'); k_ = (((mo >= 10) | (mo <= 4)) & t0.notna()).values; d, t0 = d[k_], t0.values[k_]   # 2月30日のような行は捨てる
        v = d.iloc[:, 7:31].apply(pd.to_numeric, errors='coerce').values.astype(float); v[v >= 9997] = np.nan; v = v * IT[it]; lo, hi = LIM.get(it, (-10, 2000)); v[(v < lo) | (v > hi)] = np.nan
        O[it].append(pd.DataFrame(dict(t=(t0[:, None] + np.arange(1, 25).astype('timedelta64[h]')).ravel(), st=np.repeat(d.iloc[:, 1].values, 24), v=v.ravel())))
R = {k: pd.concat(x).drop_duplicates(['t', 'st']).pivot(index='t', columns='st', values='v') for k, x in O.items()}
R['TEMP'] = R['TEMP'].drop(columns=[c for c, y in BAD_T.items() if int(YR) in y and c in R['TEMP']]); al = set().union(*[x.columns for x in R.values()]); print('位置の分からない局', len(al - set(S.index))); S = S[S.index.isin(al)]
pd.to_pickle(dict(st=S, **R), OUT); print(YR, {k: x.shape for k, x in R.items()}, len(S), S.index.duplicated().sum())
