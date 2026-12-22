"""先生の助言②: ブートストラップで、180事例の結果(場所・月・時刻・動き方・速さ)に幅をつける。

【ブートストラップ】 手元の標本から、重複を許して同じ数だけ選び直すことをくり返し、結果のばらつきを見る方法(Efron 1979)。
  ここでは 16冬から重複ありで 16冬を選び直し、選ばれた冬の事例をまとめて使う(同じ冬の事例は似やすいので、冬ごとにまとめて選ぶ)。
  2000回くり返し、下から 2.5% と 97.5% の値を 95% の幅とする。比べるため、180事例を1つずつ選び直す場合も計算する。
【対象】 (1) 0.05°セルごとの事例数 (2) 月・開始時刻の割合 (3) 格子 × 事例の動き方の割合 (4) 地域ごとの速さ (5) セルごとの速さ・停滞の地図
【観測点の抜き方との比較】 kanto_thinning.py の無作為20通りの幅と、同じ 10〜90% の幅で比べる。
分かるのは「どの冬・どの事例が入ったか」による幅だけで、しきい値や補間の仕方による違いは入らない。
出力: <data>/bootstrap/summary.md、cells.csv、speed_cells.csv、bars.csv、<figures>/4_compare/bootstrap_maps.png、bootstrap_bars.png、bootstrap_speed.png
使い方: python3 kanto_bootstrap.py <data> <figures> <viewer> <標高タイルのフォルダ>
"""
import sys, os, json, math
import numpy as np, pandas as pd
import kanto_grid as K
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from kanto_dem import load_dem
from kanto_speed_cells import cell_events, REG, TYPES, JP
plt.rcParams['font.family'] = 'IPAGothic'
D, Fg, VW, DEM = sys.argv[1:5]; O = f'{D}/bootstrap'; os.makedirs(O, exist_ok=True)
NB = 2000; rng = np.random.default_rng(20261222); NY, NX = len(K.LAT), len(K.LON)
SA = pd.read_csv(f'{D}/speed_spans_all.csv', parse_dates=['start', 'end']); keep = SA.event.isin(pd.read_csv(f'{D}/speed_spans.csv').event).values      # SA = 外す前の226事例
SP = SA[keep].reset_index(drop=True); N = len(SP); NA = len(SA)
yr = np.where(SP.start.dt.month >= 11, SP.start.dt.year, SP.start.dt.year - 1); Y = np.arange(2009, 2025); wi = yr - 2009
WW = rng.multinomial(16, np.ones(16) / 16, size=NB)              # [回, 冬] その冬が選ばれた回数
W = WW[:, wi].astype(float)                                       # [回, 事例] 事例の重み(冬ごと)
ci = lambda a, lo=2.5, hi=97.5: (np.nanpercentile(a, lo, 0), np.nanpercentile(a, hi, 0))

# (1) セルごとの事例数
z = dict(np.load(f'{D}/nm_runs.npz')); off = np.r_[0, np.cumsum(z['ncell'])]
sel = np.flatnonzero((z['k'] == 1) & (z['len'] >= 50) & ((z['dv'] >= K.WIND_MIN) | (z['de'] >= K.WIND_MIN))); t = z['t'][sel]
MA = np.zeros((NA, NY * NX), np.float32)
for i, (s, e) in enumerate(zip(SA.start, SA.end)):
    for q in sel[(t >= s.value) & (t <= e.value)]: MA[i, z['cells'][off[q]:off[q + 1]]] = 1
M = MA[keep]; cnt = M.sum(0); cntA = MA.sum(0); TH = np.load(f'{D}/thinning/maps.npz'); mask = TH['base|mask'].ravel()
df = np.abs(cntA.reshape(NY, NX) - TH['base|fixed']); assert df.max() <= 1 and (df > 0).sum() <= 10, '今の地図と一致しない'   # 線を2 km刻みの点にするときの端数で、数セルだけ1事例違う
B = W @ M; lo, hi = ci(B)
tot = W.sum(1); top = lambda a: a >= np.sort(a[..., mask], -1)[..., -int(mask.sum() * 0.1)][..., None]     # 上位10%のセル
ptop = top(B).mean(0); now = top(cnt[None])[0]
rel = (hi - lo) / 2 / np.where(cnt > 0, cnt, np.nan) * 100
KT = [k for k in TH.files if k.startswith('random') and k.endswith('|fixed')]; R20 = np.stack([TH[k].ravel() for k in KT])
w10 = lambda a: np.percentile(a, 90, 0) - np.percentile(a, 10, 0); big = mask & (cnt >= 20)
# 観測点の抜き方との比較は、抜いた試しと同じく外す前の226事例で行う
yA = np.where(SA.start.dt.month >= 11, SA.start.dt.year, SA.start.dt.year - 1) - 2009; bigA = mask & (cntA >= 20)
sta_w, win_w, ev_w = w10(R20)[bigA], w10(WW[:, yA].astype(float) @ MA)[bigA], w10(rng.multinomial(NA, np.ones(NA) / NA, size=NB).astype(float) @ MA)[bigA]
south = np.repeat(K.LAT <= 35.8 + 1e-6, NX); sb = B[:, south].sum(1) / B.sum(1) * 100
imx = B.argmax(1); mxla, mxlo = K.LAT[imx // NX], K.LON[imx % NX]
la, lo_ = np.repeat(K.LAT, NX), np.tile(K.LON, NY)
pd.DataFrame(dict(lat=la, lon=lo_, n=cnt, lo95=lo, hi95=hi, p_top10=ptop, top10_now=now))[mask].round(3).to_csv(f'{O}/cells.csv', index=False)
corr = np.array([np.corrcoef(b[mask], cnt[mask])[0, 1] for b in B])
md = [f'# ブートストラップで見た幅(先生の助言②、{N}事例、16冬から選び直し {NB}回)', '', '( )の中は 95% の幅。', '',
      '## 場所', '', f'- 1冬あたりの事例数: {N / 16:.1f}({ci(tot / 16)[0]:.1f}〜{ci(tot / 16)[1]:.1f})。冬ごとの数は {np.bincount(wi, minlength=16).min()}〜{np.bincount(wi, minlength=16).max()}',
      f'- 今の地図と選び直した地図の相関: 中央値 {np.median(corr):.3f}({ci(corr)[0]:.3f}〜{ci(corr)[1]:.3f})',
      f'- 北緯35.8°以南のセルの割合: {cnt[south].sum() / cnt.sum() * 100:.0f}%({ci(sb)[0]:.0f}〜{ci(sb)[1]:.0f}%)',
      f'- 一番多いセルが北緯35.55〜35.85°・東経139.7〜140.25°に入る割合: {((mxla > 35.54) & (mxla < 35.86) & (mxlo > 139.69) & (mxlo < 140.26)).mean() * 100:.0f}%',
      f'- 今「上位10%」に入る {int((now & mask).sum())}セルのうち、選び直しの95%以上で上位10%に入る {int((now & mask & (ptop >= .95)).sum())}セル、80%以上 {int((now & mask & (ptop >= .8)).sum())}セル',
      f'- 事例数20以上の {int(big.sum())}セルの、95%の幅の半分 ÷ 事例数: 中央値 {np.nanmedian(rel[big]):.0f}%(100事例以上のセルでは {np.nanmedian(rel[mask & (cnt >= 100)]):.0f}%)', '',
      '### 観測点の抜き方による幅との比較(外す前の226事例、事例数20以上のセル、10〜90%の幅の中央値)', '', '| 変えたもの | 幅(事例) |', '|---|---|',
      f'| 冬を選び直す | {np.median(win_w):.0f} |', f'| 事例を1つずつ選び直す | {np.median(ev_w):.0f} |', f'| 観測点を無作為に6つ抜く(20通り) | {np.median(sta_w):.0f} |',
      '', f'選び直しでは平均が今の数と同じだが、観測点を抜くと事例数そのものが減る(20通りの平均 ÷ 今 = {np.median(R20.mean(0)[bigA] / cntA[bigA]):.2f}、セルの中央値)。']

# (2) 月・開始時刻
def share(lab, order):
    I = np.array([(lab == o) for o in order]).T.astype(float); return I.sum(0) / N * 100, (W @ I) / tot[:, None] * 100
MO = [11, 12, 1, 2, 3]; mv, mb = share(SP.start.dt.month.values, MO); hb = SP.start.dt.hour.values // 3; hv, hbs = share(hb, range(8)); HL = [f'{3 * i}〜{3 * i + 3}時' for i in range(8)]
def tab(ttl, labs, v, b):
    l, h = ci(b); f = np.bincount(b.argmax(1), minlength=len(labs)) / NB * 100
    return ['', f'## {ttl}', '', '| | 割合 | 95%の幅 | 一番多くなる割合 |', '|---|---|---|---|'] + [f'| {x} | {a:.0f}% | {p:.0f}〜{q:.0f}% | {g:.0f}% |' for x, a, p, q, g in zip(labs, v, l, h, f)]
md += tab('月(事例の開始)', [f'{m}月' for m in MO], mv, mb) + tab('開始時刻', HL, hv, hbs)

# (3)(4) 格子ごとの分類と地域ごとの速さ(分け方は kanto_speed_cells.py)
ei = {e: i for i, e in enumerate(SP.event)}; P = cell_events(D); P['ei'] = P.event.map(ei); TY = TYPES
P['iy'] = np.round((P.lat - K.LAT[0]) / 0.05).astype(int); P['ix'] = np.round((P.lon - K.LON[0]) / 0.05).astype(int)
C = np.stack([np.bincount(P.ei[P.type == ty], minlength=N) for ty in TY], 1).astype(float); q = W @ C; q = q / q.sum(1, keepdims=True) * 100
md += ['', '## 動き方(格子 × 事例の割合)', '', '| | 割合 | 95%の幅 |', '|---|---|---|'] + [f'| {JP[ty]} | {C[:, i].sum() / C.sum() * 100:.0f}% | {ci(q[:, i])[0]:.0f}〜{ci(q[:, i])[1]:.0f}% |' for i, ty in enumerate(TY)]

def wmed(v, w):
    """重みつきの中央値。v [n]、w [回, n] → [回](重みがすべて0なら NaN)"""
    o = np.argsort(v); v, c = v[o], np.cumsum(w[:, o], 1); T = c[:, -1]
    a = v[np.minimum((c < T[:, None] / 2 + 1e-9).sum(1), len(v) - 1)]; b = v[np.minimum((c < T[:, None] / 2 - 1e-9).sum(1), len(v) - 1)]
    return np.where(T > 0, (a + b) / 2, np.nan)
RS = {}
md += ['', '## 地域ごとの速さ(km/h、事例ごとの中央値の中央値)', '', '| 地域 | 暖気移流 | 寒気移流 | 暖気 − 寒気 |', '|---|---|---|---|']
for nm, f in REG.items():
    r = {}
    for ty in ('adv', 'ret'):
        e = P[(P.type == ty) & f(P)].groupby('ei').v.median().abs(); b = wmed(e.values, W[:, e.index]); r[ty] = (float(e.median()), *ci(b), len(e), b)
    RS[nm] = r; d = ci(r['adv'][4] - r['ret'][4]); g = lambda x: f'{x[0]:.1f}({x[1]:.1f}〜{x[2]:.1f})、{x[3]}事例'
    md.append(f"| {nm} | {g(r['adv'])} | {g(r['ret'])} | {r['adv'][0] - r['ret'][0]:+.1f}({d[0]:+.1f}〜{d[1]:+.1f}) |")

# 海岸からの距離ごとの、停滞の割合(格子 × 事例をまとめた割合。距離は kanto_stall_terrain.py の結果)
T = pd.read_csv(f'{D}/stall_terrain_cells.csv'); P = P.merge(T[['clat', 'clon', 'coast_km']].rename(columns=dict(clat='lat', clon='lon')), on=['lat', 'lon'], how='left')
BD = [(0, 5), (5, 10), (10, 20), (20, 30), (30, 50), (50, 999)]; X = []
for a, b in BD:
    m = (P.coast_km >= a) & (P.coast_km < b); n, k = (np.bincount(P.ei[m & c], minlength=N).astype(float) for c in (True, P.type == 'stall')); X.append((k.sum() / n.sum() * 100, (W @ k) / (W @ n) * 100, int(n.sum())))
md += ['', '## 海岸からの距離と停滞の割合(格子 × 事例)', '', '| 距離 | 停滞の割合 | 95%の幅 | 格子 × 事例 |', '|---|---|---|---|'] + [f'| {a}〜{b if b < 999 else ""} km | {v:.0f}% | {ci(w)[0]:.0f}〜{ci(w)[1]:.0f}% | {n} |' for (a, b), (v, w, n) in zip(BD, X)]
o = np.max([X[i][1] for i in (0, 2, 3, 4, 5)], 0); md.append(f'\n5〜10 km の割合が一番高くなる回: {(X[1][1] > o).mean() * 100:.0f}%')

bars = [(k, l, a, *c) for k, labs, v, b in (('month', MO, mv, mb), ('hour', HL, hv, hbs)) for l, a, *c in zip(labs, v, *ci(b))]
bars += [(ty, nm, *RS[nm][ty][:3]) for ty in ('adv', 'ret') for nm in REG]
pd.DataFrame(bars, columns=['kind', 'label', 'value', 'lo95', 'hi95']).round(2).to_csv(f'{O}/bars.csv', index=False)      # 月・時刻・地域の速さと95%の幅(スライドの図にも使う)

# (5) セルごとの速さと停滞
MAP = {}; rows = []
for ty in ('adv', 'ret'):
    v0, wd = np.full((NY, NX), np.nan), np.full((NY, NX), np.nan)
    for (iy, ix), g in P[P.type == ty].groupby(['iy', 'ix']):
        e = g.groupby('ei').v.median().abs()
        if len(e) < 5: continue
        a, b = ci(wmed(e.values, W[:, e.index])); v0[iy, ix] = e.median(); wd[iy, ix] = b - a; rows.append((ty, K.LAT[iy], K.LON[ix], len(e), e.median(), a, b))
    MAP[ty] = (v0, wd)
x = P[P.type == 'stall'].drop_duplicates(['ei', 'iy', 'ix']); Ms = np.zeros((N, NY * NX), np.float32); Ms[x.ei, x.iy * NX + x.ix] = 1
st = Ms.sum(0); SB = W @ Ms; sl, sh = ci(SB); pst = top(SB).mean(0); snow = top(st[None])[0]
rows += [('stall', la[i], lo_[i], int(st[i]), st[i], sl[i], sh[i]) for i in np.flatnonzero(st > 0)]
R = pd.DataFrame(rows, columns=['type', 'lat', 'lon', 'n_events', 'value', 'lo95', 'hi95']); R.round(2).to_csv(f'{O}/speed_cells.csv', index=False)
md += ['', '## セルごとの地図', '']
for ty in ('adv', 'ret'):
    r = R[R.type == ty]; md.append(f'- {JP[ty]}の速さ: {len(r)}セル(5事例以上)。値の中央値 {r.value.median():.1f} km/h に対し、95%の幅(上 − 下)の中央値は {(r.hi95 - r.lo95).median():.1f} km/h。'
                                   + '、'.join(f'{a}〜{b - 1 if b < 999 else ""}事例のセル({len(h)}個)では {(h.hi95 - h.lo95).median():.1f}' for a, b in ((5, 10), (10, 20), (20, 999)) if len(h := r[(r.n_events >= a) & (r.n_events < b)])))
md.append(f'- 停滞: 今の上位10%の {int((snow & mask).sum())}セルのうち、選び直しの95%以上で上位10%に入る {int((snow & mask & (pst >= .95)).sum())}セル、80%以上 {int((snow & mask & (pst >= .8)).sum())}セル')
open(f'{O}/summary.md', 'w').write('\n'.join(md) + '\n'); print('\n'.join(md))

# 図
_, sea, _, _ = load_dem(VW, DEM); meta = json.load(open(f'{VW}/events.json')); Zm = 2 ** meta['zoom']
SLO = (np.arange(sea.shape[1])[::4] / 256 + meta['tx0']) / Zm * 360 - 180
SLA = np.degrees(np.arctan(np.sinh(math.pi * (1 - 2 * (np.arange(sea.shape[0])[::4] / 256 + meta['ty0']) / Zm)))); SEA = sea[::4, ::4].astype(float)
EXT = [K.LON[0] - .025, K.LON[-1] + .025, K.LAT[0] - .025, K.LAT[-1] + .025]; mk = mask.reshape(NY, NX)
def panel(a, zz, ttl, cmap, v0, v1, lab, fig, m=mk):
    im = a.imshow(np.where(m, np.reshape(zz, (NY, NX)), np.nan), origin='lower', extent=EXT, cmap=cmap, vmin=v0, vmax=v1, aspect=1 / np.cos(np.radians(36)))
    a.contour(SLO, SLA, SEA, levels=[.5], colors='#5b6b7a', linewidths=.8); a.set_xlim(*EXT[:2]); a.set_ylim(*EXT[2:]); a.set_xticks([139, 139.5, 140, 140.5, 141]); a.set_title(ttl, fontsize=12); a.tick_params(labelsize=8)
    fig.colorbar(im, ax=a, label=lab, shrink=.75)
fig, ax = plt.subplots(1, 4, figsize=(21, 5.6), layout='constrained')
panel(ax[0], cnt, f'今の事例数({N}事例)', 'YlOrRd', 0, cnt.max(), '事例数', fig); panel(ax[1], lo, '95%の幅の下の端', 'YlOrRd', 0, cnt.max(), '事例数', fig); panel(ax[2], hi, '95%の幅の上の端', 'YlOrRd', 0, cnt.max(), '事例数', fig)
panel(ax[3], ptop * 100, '選び直しても「上位10%の多いセル」に入る割合', 'Blues', 0, 100, '割合 (%)', fig); fig.savefig(f'{Fg}/4_compare/bootstrap_maps.png', dpi=80); plt.close(fig)
fig, ax = plt.subplots(1, 3, figsize=(18, 5.4), layout='constrained')
for a, labs, v, b, ttl in ((ax[0], [f'{m}月' for m in MO], mv, mb, '月ごとの割合'), (ax[1], HL, hv, hbs, '開始時刻ごとの割合')):
    l, h = ci(b); a.bar(range(len(labs)), v, color='#7fb2ec', width=.7); a.errorbar(range(len(labs)), v, [np.maximum(v - l, 0), np.maximum(h - v, 0)], fmt='none', ecolor='#22303f', capsize=5, lw=1.6)
    a.set_xticks(range(len(labs)), labs, fontsize=10); a.set_ylabel('事例の割合 (%)'); a.set_title(ttl, fontsize=12.5); a.set_ylim(0)
for j, (ty, c) in enumerate((('adv', '#d1495b'), ('ret', '#257de0'))):
    yy = -np.arange(len(REG)) - (j - .5) * .3; r = [RS[k][ty] for k in REG]; m = np.array([q[0] for q in r])
    ax[2].errorbar(m, yy, xerr=[m - [q[1] for q in r], [q[2] for q in r] - m], fmt='o', ms=8, color=c, capsize=4, lw=1.8, label=JP[ty])
ax[2].set_yticks(-np.arange(len(REG)), list(REG), fontsize=10); ax[2].set_xlim(0); ax[2].set_ylim(-len(REG) + .4, 1.1); ax[2].set_xlabel('速さ (km/h)'); ax[2].set_title('地域ごとの速さ', fontsize=12.5); ax[2].legend(frameon=False, loc='upper right', ncol=2, fontsize=9.5)
for a in ax: a.spines[['top', 'right']].set_visible(False)
fig.suptitle('点・棒 = 今の値、線 = 95%の幅(16冬を選び直し)', fontsize=12); fig.savefig(f'{Fg}/4_compare/bootstrap_bars.png', dpi=85); plt.close(fig)
fig, ax = plt.subplots(2, 3, figsize=(17, 11), layout='constrained'); all_ = np.ones((NY, NX), bool)
for i, ty in enumerate(('adv', 'ret')):
    v0, wd = MAP[ty]; panel(ax[0, i], v0, f'{JP[ty]}の速さ', 'YlOrRd', 0, 20, 'km/h', fig, all_); panel(ax[1, i], wd, f'{JP[ty]}の速さの95%の幅(上 − 下)', 'Purples', 0, 20, 'km/h', fig, all_)
panel(ax[0, 2], np.where(st > 0, st, np.nan), '停滞の事例数', 'YlOrRd', 0, st.max(), '事例数', fig, all_); panel(ax[1, 2], np.where(st > 0, pst * 100, np.nan), '停滞が「上位10%の多いセル」に入る割合', 'Blues', 0, 100, '割合 (%)', fig, all_)
fig.savefig(f'{Fg}/4_compare/bootstrap_speed.png', dpi=75); plt.close(fig)
