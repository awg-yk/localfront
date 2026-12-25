"""スライド用: しきい値を1つずつ変えたときの事例数。使い方: python3 make_slide_thresholds.py <threshold_sensitivity.csv> <出力 png>(900 × 640 で表示)"""
import sys
import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'IPAGothic'
O = pd.read_csv(sys.argv[1]).drop_duplicates(['風', '傾度', 'FF']); INK, SUB, G, C1, C2 = '#14213D', '#5B6573', '#DDD9CF', '#2F5D8A', '#C9D3DE'
P = [('海からの風の下限', O[(O.傾度 == 20) & (O.FF == 1)].sort_values('風', ascending=False), '風', 5, lambda v: f'{v} m/s'),
     ('温度傾度(上位何%まで)', O[(O.風 == 5) & (O.FF == 1) & (O.傾度 != 15) & (O.傾度 != 25)].sort_values('傾度'), '傾度', 20, lambda v: f'上位{v}%'),
     ('前線形成関数の下限', O[(O.風 == 5) & (O.傾度 == 20) & (O.FF != 1.5)].sort_values('FF', ascending=False), 'FF', 1, lambda v: f'{v:g}')]
fig = plt.figure(figsize=(9, 6.4)); n = sum(len(p[1]) for p in P); x = fig.add_axes([.005, .01, .99, .95]); y = 0; tick = []
for X, s in ((545, '確認済みの\n前線を検出'), (685, '前線でない\n10事例を検出')): x.text(X, -.35, s, ha='center', va='center', fontsize=14, color=SUB, linespacing=1.1)
for t, d, col, base, f in P:
    x.text(-172, y - .05, t, fontsize=16.5, color=INK, va='center'); y += .95
    for r in d.itertuples():
        b = getattr(r, col) == base; x.barh(y, r.事例, .72, color=C1 if b else C2); x.text(r.事例 + 6, y, f'{r.事例}', va='center', fontsize=16, color=INK)
        x.text(-8, y, f(getattr(r, col)) + (' 採用' if b else ''), ha='right', va='center', fontsize=15.5, color=INK); x.text(545, y, f'{r.確認済み}/44', ha='center', va='center', fontsize=16, color=INK); x.text(685, y, f'{r.違う10}', ha='center', va='center', fontsize=16, color=INK)
        if b: x.axhspan(y - .48, y + .48, color='#F6E9DF', zorder=0, lw=0)
        y += .95
    y += .25
x.set_xlim(-175, 760); x.set_ylim(y - .4, -1.0); x.axis('off'); fig.savefig(sys.argv[2], dpi=200, facecolor='white')
