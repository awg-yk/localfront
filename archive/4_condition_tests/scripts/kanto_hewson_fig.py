"""kanto_hewson_test.py の線を4つの時刻で描く。使い方: PYTHONPATH=.:<このフォルダ> python3 kanto_hewson_fig.py <hourly.pkl> <stations.csv> <data> <viewer(海岸線は使わない)> <図.png>"""
import sys, pickle, numpy as np, pandas as pd, kanto_grid as K, kanto_front_line as FL, kanto_hewson_test as HW
from kanto_common import load_stations
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams['font.family'] = 'IPAGothic'
A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy); THR = float(HW.threshold(sys.argv[3])); fig, ax = plt.subplots(1, 4, figsize=(20, 6.6)); g = lambda p: (p[:, 0] / K.KX + 140, p[:, 1] / K.KY + 36)
for a, t in zip(ax, ('2009-12-30 20:00', '2013-03-10 09:00', '2023-12-21 07:00', '2019-11-23 07:00')):
    t = pd.Timestamp(t); q = lambda c: np.array([A[n][~A[n].index.duplicated()][c].get(t, np.nan) for n in names]); ws, wd = q('ws'), np.radians(q('wd')); V, U = -ws * np.cos(wd), -ws * np.sin(wd); F, Vg, Ug = (K.interp(xy, z, mask) for z in (q('temp'), V, U))
    m = a.pcolormesh(K.LON, K.LAT, K.gradients(F)[0], cmap='Greys', vmin=0, vmax=60, shading='nearest'); c = a.contour(K.LON, K.LAT, np.ma.masked_invalid(F), levels=np.arange(-10, 30, 1), colors='#a34700', linewidths=.6); a.clabel(c, fontsize=8); a.quiver(*g(xy), U, V, scale=130, width=.003, color='#444')
    for k, L, col in (('今の線', [r['xy'] for r in FL.lines(F, Vg, Ug, THR)], '#2a78d6'), ('Hewson の線', HW.hewson(F, 10, THR, True)[0], '#e34948')):
        for i, p in enumerate(L): a.plot(*g(p), color=col, lw=3.2, label=k if i == 0 else None)
    a.set_title(t.strftime('%Y-%m-%d %H時'), fontsize=16); a.set_aspect(1.235); a.legend(loc='upper left', fontsize=12); a.set_xticks([]); a.set_yticks([]); a.set_xlim(138.7, 141); a.set_ylim(34.8, 37)
fig.tight_layout(); fig.savefig(sys.argv[5], dpi=90, facecolor='white')
