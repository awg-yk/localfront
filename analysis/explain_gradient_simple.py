"""温度傾度の一番簡単な説明図。2023-12-15 21時JST、東経140.0°に沿った南北の気温(補間した線)だけを描き、
「20 kmで何℃変わるか」を2か所で示す: 前線の所(急に変わる)と、ふだんの所(ほとんど変わらない)。
しきい値 22.6 ℃/100 km = 20 kmで約4.5 ℃。
使い方: python3 explain_gradient_simple.py <hourly.pkl> <stations.csv> <出力png>
"""
import sys, pickle, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import kanto_grid as K
from kanto_front_hourly import load_stations

A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2])
names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
t = pd.Timestamp('2023-12-15 21:00'); T = np.array([A[n].temp.get(t, np.nan) for n in names])
F = K.interp(xy, T, mask); j = np.argmin(abs(K.LON - 140.0)); y = (K.LAT - 36) * K.KY       # 北緯36°を原点とした南北の距離 [km]
ok = np.isfinite(F[:, j]); d, f = y[ok], F[ok, j]
fig, ax = plt.subplots(figsize=(9, 4.6)); ax.plot(d, f, 'r-', lw=2.5)
def span(c, w=20, col='C0', label=''):
    a, b = c - w / 2, c + w / 2; ta, tb = np.interp(a, d, f), np.interp(b, d, f)
    ax.annotate('', (b, tb), (a, ta), arrowprops=dict(arrowstyle='<->', color=col, lw=2)); ax.plot([a, b], [ta, ta], ':', color=col); ax.plot([b, b], [ta, tb], ':', color=col)
    ax.text(b + 4, (ta + tb) / 2, f'{label}\n20 km: {abs(ta - tb):.1f} C', color=col, fontsize=11, va='center')
span(-30, col='green', label='Front'); span(30, col='gray', label='Usual')
ax.set_xlabel('distance north of 36N along 140.0E (km)    <- south    north ->'); ax.set_ylabel('temperature (C)')
ax.set_title('Temperature along a north-south line, 2023-12-15 21 JST\nGradient = how many C the temperature changes per 20 km.  Threshold = 4.5 C per 20 km', fontsize=10)
fig.tight_layout(); fig.savefig(sys.argv[3], dpi=90)
