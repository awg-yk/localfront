"""藤部 (1990) の風のレジーム(NE・SE・SW)で時刻を分け、関東の気温・風・海面気圧の合成図を作る。

レジーム(藤部 1990, Climatology of the Coastal Front in the Kanto Plain, 3.2 節と同じ決め方。毎時):
  NE = 銚子の風が北北東〜東北東(22.5〜67.5°)で 5 m/s 以上
  SE = 銚子の風が東〜南南東(90〜157.5°)で 5 m/s 以上
  SW = 館山の風が南〜西南西(180〜247.5°)で 5 m/s 以上
  (SW と NE・SE が同時に当てはまる時刻は両方に数える。藤部も3つを別々に数えている)
合成するもの(レジームごとの時刻の平均):
  色   = 気温の差 ΔT(各地点の気温 − 銚子の気温。SW は − 館山の気温)。藤部の ΔT と同じ。地点の値を薄板スプラインで補間
  矢印 = アメダスの風の平均(東西・南北の成分を平均。静穏は 0)
  紫の線 = 海面気圧の偏差(気象官署13地点の各値 − 関東12官署の平均)を補間した等圧線、0.5 hPa ごと。藤部の図21は本州・四国の
         平均からの差で、ここは関東の平均からの差。12官署がそろった時刻だけ使う
図1(regime_composite.png): 上段 = 11〜3月の全時刻(2009/10〜2024/25 の16冬)、下段 = 事例のある時刻
  (明瞭な前線132事例と、南北向きの線の124事例、各事例の始まり〜終わり)
図2(cad_composite.png): 天気図で尾根あり(19事例 = 等圧線の条件で選んだ17 + 上空の風だけの候補2)と、尾根なし(6事例 = 選んだ2 + 上空の風だけ4)の時刻。「判断できない」1事例は除く
藤部の図21は雨の降っている時刻だけの合成図。ここでは雨で分けていない。
出力: <figures>/6_cad/regime_composite.png、cad_composite.png、<data>/regime_composite.md
使い方: python3 kanto_regime_composite.py <hourly.pkl> <stations.csv> <data> <figures> <viewer> <標高タイルのフォルダ>
"""
import sys, pickle, math
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.interpolate import RBFInterpolator
from scipy.spatial import ConvexHull
import kanto_grid as K
from kanto_common import load_stations
from kanto_dem import load_dem, draw_relief

PK, SC, D, Fg, VW, DEM = sys.argv[1:7]
A = pickle.load(open(PK, 'rb')); S = load_stations(SC)
names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
IDX = pd.date_range('2009-11-01 01:00', '2025-04-01 00:00', freq='h'); IDX = IDX[IDX.month.isin([11, 12, 1, 2, 3])]
TT = pd.DataFrame({n: A[n].temp.reindex(IDX) for n in names})
WS = pd.DataFrame({n: A[n].ws.reindex(IDX) for n in names}); WD = pd.DataFrame({n: A[n].wd.reindex(IDX) for n in names})
U = (-WS * np.sin(np.radians(WD))).where(WS > 0, 0.0).where(WS.notna())
V = (-WS * np.cos(np.radians(WD))).where(WS > 0, 0.0).where(WS.notna())

ch, ta = A['銚子'].reindex(IDX), A['館山'].reindex(IDX)
REG = {'NE': (ch.ws >= 5) & ch.wd.between(22.5, 67.5), 'SE': (ch.ws >= 5) & ch.wd.between(90, 157.5),
       'SW': (ta.ws >= 5) & ta.wd.between(180, 247.5)}
REF = {'NE': '銚子', 'SE': '銚子', 'SW': '館山'}

PST = {'水戸': (36.380, 140.467), 'つくば（館野）': (36.057, 140.125), '宇都宮': (36.548, 139.868), '前橋': (36.405, 139.060),
       '熊谷': (36.150, 139.380), '秩父': (35.992, 139.077), '東京': (35.692, 139.750), '銚子': (35.738, 140.857),
       '千葉': (35.602, 140.103), '勝浦': (35.150, 140.320), '館山': (34.987, 139.865), '横浜': (35.438, 139.652), '三宅島': (34.119, 139.521)}
K12 = list(PST)[:12]
P = pd.read_csv(f'{D}/slp_hourly.csv.gz', parse_dates=['time'], index_col='time')[list(PST)].reindex(IDX)
full = P[K12].notna().all(axis=1)
PA = P.sub(P[K12].mean(axis=1), axis=0).where(full, axis=0)
pxy = np.c_[[(PST[n][1] - 140) * K.KX for n in PST], [(PST[n][0] - 36) * K.KY for n in PST]]
hull = ConvexHull(pxy); eq = hull.equations
gpts = np.c_[K.GX.ravel(), K.GY.ravel()]
pmask = ((gpts @ eq[:, :2].T + eq[:, 2]).max(axis=1) <= 20).reshape(K.GX.shape)

E_, sea_, px, py = load_dem(VW, DEM)
GXp, GYp = px(np.array(K.LON))[None, :] + 0 * K.GX, py(np.array(K.LAT))[:, None] + 0 * K.GY
X0, X1, Y0, Y1 = px(139.0), px(141.0), py(37.2), py(34.9)
sx = np.array([px(S[n][1]) for n in names]); sy = np.array([py(S[n][0]) for n in names])


def composite(hours, reg_ref):
    h = pd.DatetimeIndex(hours)
    dT = TT.loc[h].sub(TT.loc[h, reg_ref], axis=0).mean()
    u, v = U.loc[h].mean(), V.loc[h].mean()
    pa = PA.loc[h].mean(); hp = int(PA.loc[h, K12[0]].notna().sum())
    T = K.interp(xy, dT[names].values, mask)
    ok = pa.notna().values
    f = RBFInterpolator(pxy[ok], pa.values[ok], kernel='thin_plate_spline', smoothing=0.0)
    Pg = np.full(K.GX.shape, np.nan); Pg[pmask] = f(gpts[pmask.ravel()])
    return T, u[names].values, v[names].values, Pg, pa, dT, hp


def panel(ax, comp, title):
    T, u, v, Pg, pa, dT, hp = comp
    draw_relief(ax, E_, sea_)
    im = ax.pcolormesh(GXp, GYp, np.ma.masked_invalid(T), cmap='RdBu_r', vmin=-8, vmax=8, alpha=0.6, shading='nearest')
    lv = np.arange(np.floor(np.nanmin(Pg) * 2) / 2, np.nanmax(Pg) + 0.5, 0.5)
    cs = ax.contour(GXp, GYp, Pg, levels=lv, colors='#6a3d9a', linewidths=1.3)
    ax.clabel(cs, fmt='%+.1f', fontsize=8)
    ax.quiver(sx, sy, u, v, angles='uv', scale=60, width=0.004, color='k', scale_units='width')
    ax.set_xlim(X0, X1); ax.set_ylim(Y1, Y0); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=10)
    return im


L = ['# 藤部 (1990) の風のレジームで分けた合成図', '',
     '時刻の数は、気温・風の合成に使った時刻(海面気圧は12官署がそろった時刻だけ、かっこ内)。',
     'ΔT = 各地点の気温 − 銚子(SW は館山)。気圧の偏差 = 各官署 − 関東12官署の平均(hPa)。', '']
# 事例のある時刻
ev_h = set()
for f_, a_, b_ in ((f'{D}/speed_spans.csv', 'start', 'end'), (f'{D}/ns_cad_profiler.csv', 'start', 'end')):
    t = pd.read_csv(f_, parse_dates=[a_, b_])
    for a, b in zip(t[a_], t[b_]): ev_h |= set(pd.date_range(a, b, freq='h'))
ev_h = pd.DatetimeIndex(sorted(ev_h)).intersection(IDX)
fig, axs = plt.subplots(2, 3, figsize=(16, 13))
L += ['| | NE | SE | SW |', '|---|---|---|---|']
rows = []
for r, (lab, base) in enumerate((('all Nov-Mar hours', IDX), ('front-event hours', ev_h))):
    cnt = []
    for c, k in enumerate(('NE', 'SE', 'SW')):
        hrs = base[REG[k].reindex(base).fillna(False).values]
        comp = composite(hrs, REF[k]); cnt.append(f'{len(hrs)}({comp[6]})')
        im = panel(axs[r, c], comp, f'{k} regime, {lab}\n{len(hrs)} h  (dT vs {"Choshi" if k != "SW" else "Tateyama"})')
        pa = comp[4]; dT = comp[5]
        rows.append(dict(set=('全時刻' if r == 0 else '事例'), regime=k, hours=len(hrs),
                         p_inland=round(pa[['前橋', '熊谷', '宇都宮']].mean(), 2), p_coast=round(pa[['銚子', '勝浦', '館山']].mean(), 2),
                         dT_inland=round(dT[['前橋', '熊谷', '宇都宮']].mean(), 1)))
    L.append(f'| {"11〜3月の全時刻" if r == 0 else "事例のある時刻"} | ' + ' | '.join(cnt) + ' |')
fig.colorbar(im, ax=axs, shrink=0.5, label='temperature difference from Choshi / Tateyama (°C)')
fig.suptitle("Composites by Fujibe's (1990) wind regime, Nov-Mar 2009/10-2024/25\n"
             "top: all hours / bottom: hours of the 132 clear + 124 N-S front events\n"
             "color = dT, arrows = AMeDAS mean wind, purple = sea-level pressure departure from the Kanto 12-station mean (0.5 hPa)", fontsize=12)
fig.savefig(f'{Fg}/6_cad/regime_composite.png', dpi=100, bbox_inches='tight'); plt.close(fig)
R = pd.DataFrame(rows)
L += ['', '内陸(前橋・熊谷・宇都宮)と海岸(銚子・勝浦・館山)の気圧の偏差(hPa)と、内陸の ΔT(℃):', '', R.to_string(index=False), '']

# CAD: 天気図で尾根あり / なし
J = pd.read_csv(f'{D}/cad_chart_labels.csv', parse_dates=['start']).merge(
    pd.read_csv(f'{D}/cad_isobar_events.csv', parse_dates=['start', 'end'])[['start', 'end']], on='start')
fig, axs = plt.subplots(1, 2, figsize=(11, 6.8))
for ax, (lab, m) in zip(axs, (('ridge on chart', J.ridge == 'あり'), ('no ridge on chart', J.ridge == 'なし'))):
    hrs = sorted({t for a, b in zip(J[m].start, J[m].end) for t in pd.date_range(a, b, freq='h')})
    comp = composite(hrs, '銚子')
    im = panel(ax, comp, f'CAD check: {lab}\n{m.sum()} events, {len(hrs)} h  (dT vs Choshi)')
    pa = comp[4]
    L.append(f'天気図で{"尾根あり" if "no" not in lab else "尾根なし"}: {m.sum()}事例 {len(hrs)}時間。内陸の気圧の偏差 {pa[["前橋", "熊谷", "宇都宮"]].mean():+.2f}、'
             f'海岸 {pa[["銚子", "勝浦", "館山"]].mean():+.2f} hPa、内陸の ΔT {comp[5][["前橋", "熊谷", "宇都宮"]].mean():+.1f} ℃')
fig.colorbar(im, ax=axs, shrink=0.6, label='temperature difference from Choshi (°C)')
fig.suptitle('CAD candidates (20 by isobar criterion + 6 by upper wind only), split by the weather-chart check\n'
             'color = dT vs Choshi, arrows = AMeDAS mean wind, purple = SLP departure from Kanto mean (0.5 hPa)', fontsize=11)
fig.savefig(f'{Fg}/6_cad/cad_composite.png', dpi=100, bbox_inches='tight'); plt.close(fig)
open(f'{D}/regime_composite.md', 'w').write('\n'.join(L)); print('\n'.join(L))
