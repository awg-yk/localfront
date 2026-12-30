"""説明用: 狭い前線(北側 北風5 m/s・5 ℃、南側 南風10 m/s・15 ℃、間の変わり目の幅 約5 km)を、アメダス60地点の値だけから補間すると、どう見えるか(ユーザーの質問、2026-12-30)。
人工の前線を東西に置き、位置を1 km ずつ動かして、今の方法(薄板スプライン + 10 kmのならし + 前線形成関数)と同じ計算をする。経度は LON の範囲の平均。
使い方: python3 explain_interp_wind.py <hourly.pkl> <地点.csv> <出力.png>"""
import sys, pickle
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.font_manager as fm
import kanto_grid as K, kanto_front_line as FL
from kanto_common import load_stations
HP, SPT, OUT = sys.argv[1:4]; VN, VS, TN, TS, WID = -5., 10., 5., 15., 5.; plt.rcParams['font.family'] = next(f.name for f in fm.fontManager.ttflist if 'CJK JP' in f.name or 'Gothic' in f.name)
P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; del P; xy = K.station_xy(S, N); mask = K.make_mask(xy); COL = [i for i, x in enumerate((K.LON - 140) * K.KX) if -50 <= x <= 30]; Y = (K.LAT - 36) * K.KY
step = lambda y, y0, a, b: (a + b) / 2 + (a - b) / 2 * np.tanh((y - y0) / (WID / 2 / np.arctanh(.8)))     # 幅 WID の間に、変化の80%


def run(y0):
    V = K.interp(xy, step(xy[:, 1], y0, VN, VS), mask); T = K.interp(xy, step(xy[:, 1], y0, TN, TS), mask); p = FL.prepare(T, V, np.where(mask, 0., np.nan)); return T, V, p


def zero(y, v):
    k = np.flatnonzero((v[:-1] > 0) & (v[1:] <= 0)); return np.nan if not len(k) else y[k[0]] + (y[k[0] + 1] - y[k[0]]) * v[k[0]] / (v[k[0]] - v[k[0] + 1])


if __name__ == '__main__':
    r = []; pr = []; ny = np.linspace(Y[0], Y[-1], 2000)
    for y0 in np.arange(-55, -14, 2.):
        T, V, p = run(y0); W = FL.smooth(V, FL.SIG)
        for c in COL:
            ok = np.isfinite(W[:, c])
            if ok.sum() < 20 or Y[ok].min() > y0 - 25: continue
            v = np.interp(ny, Y[ok], W[ok, c]); h = lambda q: zero(ny, v - q); F = np.where(np.isfinite(p['H'][ok, c]), p['H'][ok, c], 0); r.append((zero(ny, v) - y0, h(VN + 1.5) - h(VS - 1.5), Y[ok][F.argmax()] - y0, F.max())); g = np.arange(-30, 31.); pr.append(np.interp(g, ny - y0, v))
    r = np.array(r); q = lambda x, d=1: np.nanpercentile(x, [50, 10, 90]).round(d); z0 = zero(ny, step(ny, 0, VN, VS)); print('点', len(r), ' 本当の0 m/s の位置', round(z0, 1)); print('中央・10・90%: 0 m/s の位置', q(r[:, 0]), ' 変わり目の幅', q(r[:, 1]), ' F最大の位置', q(r[:, 2]), ' F最大値', q(r[:, 3], 0), ' 本当のF最大', round((VS - VN) / 2 * np.arctanh(.8) * 2 / WID * (TS - TN) / 2 * np.arctanh(.8) * 2 / WID * 360))
    f, (a, b) = plt.subplots(2, 1, figsize=(9.5, 8.6), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.25], hspace=.28)); x = np.linspace(-30, 30, 400); top = 700 * (1 - np.exp(-np.clip(x, 0, None) / 12)); a.fill_between(x, 0, top, color='#b9d3ee'); a.fill_between(x, top, 1500, color='#fbdcc4'); ar = lambda x0, y0, x1, y1, c: a.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='-|>', color=c, lw=2.6, mutation_scale=17))
    for h in (120, 420, 760): ar(-27, h, -9 + h / 90, h, '#c0392b')
    for q_ in ((-3, 140, 5, 560), (3, 620, 17, 900), (15, 1010, 28, 1090)): ar(*q_, '#c0392b')
    for q_ in ((27, 130, 17, 130), (25, 380, 17, 380)): ar(*q_, '#1f5fa8')
    a.text(-27, 1180, '暖気(南風 10 m/s)', color='#8e2a1e', fontsize=12); a.text(-7.5, 1180, '前線で上昇し、寒気の上を進む', color='#8e2a1e', fontsize=12); a.text(9.2, 215, '寒気(北風 5 m/s)', color='#174a80', fontsize=12); a.set(ylim=(0, 1500), ylabel='高さ(m)'); a.set_title('実際の空気の動き(模式図。高さ方向を大きくのばしてある)', loc='left', fontsize=13)
    pr = np.array(pr); b.axhline(0, color='#888', lw=1); b.plot(x, step(x, 0, VN, VS), color='#222', lw=2.8, label='本当の地上風(人工の前線。変わり目の幅 5 km)'); b.fill_between(g, *np.nanpercentile(pr, [10, 90], 0), color='#8a2be2', alpha=.17, lw=0, label='紫の線の10〜90%の範囲(前線の位置と経度をずらした場合)'); b.plot(g, np.nanmedian(pr, 0), color='#8a2be2', lw=2.8, label='60地点から補間し、10 kmの幅でならした風(中央値)')
    b.set(xlim=(-30, 30), ylim=(-8, 17.5), xlabel='前線からの距離(km)  ← 南 … 北 →', ylabel='南風成分(m/s)。負は北風'); hh, ll = b.get_legend_handles_labels(); b.legend([hh[i] for i in (0, 2, 1)], [ll[i] for i in (0, 2, 1)], loc='upper right', frameon=False, fontsize=11); b.set_title('地上の風: 補間すると、変わり目が広がってゆるやかになる', loc='left', fontsize=13)
    for q_ in (a, b): q_.spines[['top', 'right']].set_visible(False); q_.tick_params(labelbottom=True)
    f.savefig(OUT, dpi=170, bbox_inches='tight')
