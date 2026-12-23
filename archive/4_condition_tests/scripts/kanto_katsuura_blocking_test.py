"""試し(2026-12-23、ユーザーの指摘): 勝浦の地上風は、西南西側の房総の丘陵で弱められたり曲げられたりするか。
勝浦の上空600 m と900 m の平均の風(5 m/s 以上)の風向ごとに、館山と勝浦の地上風の、強さ(上空との比)と向きのずれ(正 = 時計回り)を比べる。11〜3月、16冬の毎時。
使い方: python3 kanto_katsuura_blocking_test.py <data> <dem フォルダ> <viewer>"""
import sys
import numpy as np, pandas as pd
D = sys.argv[1]; P = pd.read_csv(f'{D}/profile_hourly.csv.gz', index_col=0, parse_dates=True); u, v = (P[[f'kat_{c}600', f'kat_{c}900']].mean(axis=1, skipna=False) for c in 'uv'); W = np.hypot(u, v); a = np.degrees(np.arctan2(-u, -v)) % 360
E = pd.read_csv(f'{D}/speed_spans.csv', parse_dates=['start', 'end']); E = E[E.ty.str.contains('南')]; ev = np.zeros(len(P), bool)
for s, e in zip(E.start, E.end): ev |= (P.index >= s) & (P.index <= e)
N = '北 北北東 北東 東北東 東 東南東 南東 南南東 南 南南西 南西 西南西 西 西北西 北西 北北西'.split(); k = ((a + 11.25) // 22.5 % 16)
def tab(m, t):
    print('\n' + t, int(m.sum()), '時刻'); o = []
    for i in range(16):
        q = m & (k == i)
        if q.sum() < 20: continue
        r = dict(上空=N[i], 時刻=int(q.sum()), 上空風速=round(W[q].median(), 1))
        for s, n in (('tat', '館山'), ('ktu', '勝浦')):
            w, x, y = P[f'{s}_ws'][q], P[f'{s}_u'][q], P[f'{s}_v'][q]; d = (np.degrees(np.arctan2(-x, -y)) % 360 - a[q] + 180) % 360 - 180; r |= {n + '風速': round(w.median(), 1), n + '比': round((w / W[q]).median(), 2), n + 'ずれ': round(d[w >= 1].median()), n + '45°超': round((d[w >= 1].abs() > 45).mean(), 2), n + '2m/s・北寄りでない': round(((w >= 2) & (y >= 0)).mean(), 2), n + '3m/s・北寄りでない': round(((w >= 3) & (y >= 0)).mean(), 2)}
        o.append(r)
    print(pd.DataFrame(o).to_string(index=False))
tab((W >= 5), '上空 5 m/s 以上のすべて'); tab((W >= 5) & ev, '南の型の事例中')
from scipy.ndimage import maximum_filter
from kanto_dem import load_dem
Z, sea, px, py = load_dem(sys.argv[3], sys.argv[2]); Z = np.nan_to_num(np.where(sea, 0, Z)); G = maximum_filter(Z, 9)   # 幅およそ1 km の範囲の一番高い所
print('\n風上側の地形(各地点から風上へ40 km。通り道の一番高い標高 m、その距離 km、陸の割合)')
for n, la, lo in (('勝浦', 35.15, 140.311667), ('館山', 34.986667, 139.865)):
    for i in (6, 7, 8, 9, 10, 11, 12, 13):
        t = np.radians(i * 22.5); r = np.arange(1, 40.1, .25); x, y = px(lo + r * np.sin(t) / (111.2 * np.cos(np.radians(la)))).astype(int), py(la + r * np.cos(t) / 111.2).astype(int); ok = (x >= 0) & (x < Z.shape[1]) & (y >= 0) & (y < Z.shape[0]); h = np.where(ok, G[np.clip(y, 0, Z.shape[0] - 1), np.clip(x, 0, Z.shape[1] - 1)], 0); s = ok & ~sea[np.clip(y, 0, Z.shape[0] - 1), np.clip(x, 0, Z.shape[1] - 1)]
        print(n, N[i], round(h.max()), r[h.argmax()] if h.max() > 5 else '-', round(s.mean(), 2), '' if ok.all() else f'(地図の範囲 {r[ok].max() if ok.any() else 0:.0f} km まで)')
