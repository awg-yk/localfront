"""1事例について、熊谷・勝浦・水戸の上空の風(ウィンドプロファイラ)と、同じ地点の地上の気温・南風成分(アメダス時別値)を並べる。
上段: 高さ×時刻の南北風 v(色。赤=南風、青=北風)と、1時間ごとの風の矢羽根(高さ3 kmまで)。
下段: 地上の気温(線)と南風成分(棒)。灰色の帯 = 格子法で前線ありと判定された時間。
使い方: python3 windprofiler_case_plot.py <wp.csv.gz> <hourly.pkl> <grid_front_hourly.csv> <開始> <終了> <出力png>
"""
import sys, pickle
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

W = pd.read_csv(sys.argv[1], parse_dates=['time']); A = pickle.load(open(sys.argv[2], 'rb'))
H = pd.read_csv(sys.argv[3], parse_dates=['t']).set_index('t'); lo, hi = pd.Timestamp(sys.argv[4]), pd.Timestamp(sys.argv[5])
ST = [('kumagaya', '熊谷', 'Kumagaya (inland)'), ('katsuura', '勝浦', 'Katsuura (SE coast)'), ('mito', '水戸', 'Mito (NE)')]
fig, axs = plt.subplots(2, 3, figsize=(17, 8), gridspec_kw=dict(height_ratios=[2.2, 1]), sharex=True, layout='constrained')
for j, (key, jp, en) in enumerate(ST):
    w = W[(W.station == key) & (W.time >= lo) & (W.time <= hi) & (W.height_m <= 3000)]
    P = w.pivot_table(index='height_m', columns='time', values='v')
    ax = axs[0, j]
    if len(P):
        m = ax.pcolormesh(P.columns, P.index, P.values, cmap='RdBu_r', vmin=-15, vmax=15, shading='nearest')
        b = w[w.time.dt.minute == 0]
        ax.barbs(b.time, b.height_m, b.u * 1.944, b.v * 1.944, length=5, lw=0.6)
    ax.set_ylim(0, 3000); ax.set_title(f'{en}', fontsize=11)
    if j == 0: ax.set_ylabel('height above station (m)')
    a = A.get(jp); ax2 = axs[1, j]
    if a is not None:
        s = a.loc[lo:hi]; vs = -s.ws * np.cos(np.radians(s.wd)); vs[s.ws == 0] = 0
        ax2.bar(s.index, vs, width=0.03, color=np.where(vs > 0, 'C3', 'C0'), alpha=0.6); ax2.set_ylabel('surface S-wind (m/s)')
        ax3 = ax2.twinx(); ax3.plot(s.index, s.temp, 'k-o', ms=3); ax3.set_ylabel('surface temp (C)')
    for x in (axs[0, j], ax2):
        f = H.loc[lo:hi]; f = f[f.front]
        for t in f.index: x.axvspan(t - pd.Timedelta('1h'), t, color='gray', alpha=0.25, lw=0)
    ax2.tick_params(axis='x', rotation=30)
fig.colorbar(m, ax=axs[0, :].tolist(), shrink=0.8, label='v (m/s)')
fig.suptitle(f'Wind profiler (top; color = N-S wind v, red = southerly; barbs hourly) and surface (bottom), {lo:%Y-%m-%d %H} to {hi:%m-%d %H} JST.  Gray = grid-detected front hours', fontsize=11)
fig.savefig(sys.argv[6], dpi=85)
