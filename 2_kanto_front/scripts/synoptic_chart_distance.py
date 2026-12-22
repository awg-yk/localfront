"""天気図(国会図書館の天気図、9時・21時 JST)に描かれた前線(赤 = 温暖、青 = 寒冷、紫 = 閉塞、赤と青の交互 = 停滞)と関東の距離を、色から機械的に測る。
関東 = 35.0〜36.8°N、139.0〜140.8°E の四角。画素への変換はポーラーステレオ(中央経線 140°E、30°N と 40°N の緯線の位置で合わせた。1画素 = 約4.5 km)。
使い方: python3 synoptic_chart_distance.py <data> <天気図jpgのフォルダ>
出力: data/synoptic_chart_distance.csv(事例 × 天気図)
"""
import sys, os
import numpy as np, pandas as pd
from multiprocessing import Pool
from PIL import Image
D, J = sys.argv[1:3]; F = {f[3:13]: f for f in os.listdir(J)}
K = 2214.0; Y0 = 815 - K * np.tan(np.radians(30))
yy, xx = np.mgrid[56:1064, 322:1360]
r = np.hypot(xx - 935, yy - Y0); LAT = 90 - 2 * np.degrees(np.arctan(r / K)); LON = 140 + np.degrees(np.arctan2(xx - 935, yy - Y0))
dla = np.maximum(np.maximum(35.0 - LAT, LAT - 36.8), 0) * 111.2; dlo = np.maximum(np.maximum(139.0 - LON, LON - 140.8), 0) * 111.2 * np.cos(np.radians(LAT))
KM = np.hypot(dla, dlo)


def one(h):
    a = np.asarray(Image.open(f'{J}/{F[h]}').convert('RGB')).astype(int)[56:1064, 322:1360]; R, G, B = a[..., 0], a[..., 1], a[..., 2]
    c = {'cold': (B > 170) & (R < 90) & (G < 90), 'warm': (R > 200) & (G < 70) & (B < 70), 'occ': (R > 190) & (B > 190) & (G < 110)}
    o = {'chart': h}
    for k, m in c.items():
        d = np.sort(KM[m]); o[k] = round(float(d[4])) if len(d) > 30 else np.nan   # 5番目に近い画素(ゴミよけ)
    return o


if __name__ == '__main__':
    c = pd.read_csv(f'{D}/synoptic_clues.csv', parse_dates=['start', 'end']); L = []
    for e in c.itertuples():
        for t in pd.date_range((e.start - pd.Timedelta('9h')).floor('12h'), (e.end - pd.Timedelta('9h')).ceil('12h'), freq='12h'):
            j = t + pd.Timedelta('9h'); h = t.strftime('%Y%m%d%H'); L.append(dict(event=e.event, jst=j, during=e.start <= j <= e.end, chart=h if h in F else None))
    L = pd.DataFrame(L); H = sorted(L.chart.dropna().unique())
    with Pool() as p: M = pd.DataFrame(p.map(one, H))
    X = L.merge(M, on='chart', how='left'); X['near'] = X[['cold', 'warm', 'occ']].min(axis=1); X.to_csv(f'{D}/synoptic_chart_distance.csv', index=False)
    print(len(H), '枚', X.event[X.chart.notna()].nunique(), '事例')
    for e in c.event[c.n_clues >= 2]:
        x = X[(X.event == e) & X.chart.notna()]
        if len(x): print(e, ' | '.join(f"{q.jst:%d %H}{'*' if q.during else ' '} C{q.cold:.0f} W{q.warm:.0f} O{q.occ:.0f}" for q in x.itertuples()))
