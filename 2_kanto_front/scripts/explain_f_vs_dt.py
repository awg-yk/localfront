"""前線形成関数 F と、線をはさむ隣どうしの2地点の気温差の関係を図にする(2026-12-29、ユーザーの希望。F の下限 1 ℃/100 km/時 の説明用)。
線 = 前線形成関数の下限を 0 にして選んだ線(F が小さい所も見るため。1以上の線では、1未満の所がほとんど入らない)。事例の期間中の毎時。位置を寄せる前の等温線(5 ℃以上の判定と同じ)。
F = 線と2地点を結ぶ直線が交わる所の値(10 kmの幅でならした気温と風から。2回以上交わるときは平均)。その所の温度傾度 |∇T|(grad)、ならす前の温度傾度(grad0。上位20% = 13.0 はこの値で決めた)と、風が集まる強さ F/|∇T| も出す。
気温差 = 暖かい側 − 冷たい側(線の向きで決める。負もある)。10 km より近い組だけ ℃/10 km に直す。
入力の <下限0の data> = FMIN = 0 で作った profile_runs.csv.gz と event_exclusions.csv(351事例)のフォルダ
使い方: python3 explain_f_vs_dt.py <hourly.pkl> <地点.csv> <下限0の data> <出力.png> <点の表.csv.gz>(表があれば計算しないで図だけ作る) [F の下限(省くと0。1 と ../data を渡すと、今の268事例の判定の線の表になる = explain_pair5.py の入力)。出力.png を - にすると図は作らない]"""
import sys, os, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd
import kanto_grid as K, kanto_front_line as FL, kanto_strong_lines as SL
from kanto_common import load_stations
HP, SPT, D0, OUT, TAB = sys.argv[1:6]; FL.FMIN = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0


def one(t):
    from shapely.geometry import LineString
    T = AT.loc[t].values.astype(float); G = [K.interp(xy, Z.loc[t].values.astype(float), mask) for Z in (AT, AV, AU)]; L = FL.lines(*G, 0, pick=PK[t], move=False)
    if not L: return []
    p = FL.prepare(*G); gy, gx = np.gradient(p['T'], FL.AX[0], FL.AX[1]); g = FL.RI(FL.AX, np.hypot(gx, gy) * 100, bounds_error=False); m = L[0]; ls = LineString(m['xy']); s = np.r_[0, np.cumsum(np.hypot(*np.diff(m['xy'], axis=0).T))]; o = []
    for a, b in zip(A, B):
        if not np.isfinite(T[a] - T[b]): continue
        z = ls.intersection(LineString(xy[[a, b]])); P = [e for e in ([z] if z.geom_type == 'Point' else getattr(z, 'geoms', [])) if e.geom_type == 'Point']
        if len(P) % 2 == 0: continue            # 偶数回交わる組は、両端が線の同じ側にある
        c = np.array([(e.y, e.x) for e in P]); u = m['wn'][min(np.searchsorted(s, ls.project(P[0])), len(s) - 1)]; w, k = (a, b) if (xy[a] - xy[b]) @ u > 0 else (b, a); d = np.hypot(*(xy[a] - xy[b])); o.append((t, N[w], N[k], round(d, 1), (T[w] - T[k]) / min(d, 10) * 10, float(np.mean(p['h'](c))), float(np.mean(g(c))), float(np.mean(p['f'].G(c)))))
    return o


if not os.path.exists(TAB):
    P_ = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P_]; xy = K.station_xy(S, N); mask = K.make_mask(xy); f = lambda c: pd.DataFrame({n: P_[n][~P_[n].index.duplicated()][c]['2009-10-31':'2025-04-02'] for n in N})
    AT, ws, wd = f('temp'), f('ws'), np.radians(f('wd')); del P_; AV, AU = ((-ws * fn(wd)).mask(ws == 0, 0.0) for fn in (np.cos, np.sin)); A, B = np.triu_indices(len(N), 1); k = SL.neighbours(xy); A, B = A[k], B[k]; PK = FL.picks(D0)
    X = pd.read_csv(f'{D0}/event_exclusions.csv', parse_dates=['start', 'end']); X = X[X.excluded.isna()]; H = sorted({t for a, b in zip(X.start, X.end) for t in pd.date_range(a, b, freq='h')} & set(PK))
    with Pool(4) as p: Z = pd.DataFrame([r for q in p.imap(one, H, chunksize=20) for r in q], columns=['t', 'warm', 'cold', 'km', 'dT', 'F', 'grad', 'grad0']); Z.round(3).to_csv(TAB, index=False); print('時刻', len(H), '組', len(Z))
if OUT == '-': sys.exit()
Z = pd.read_csv(TAB, parse_dates=['t']); Z['conv'] = Z.F / Z.grad; r = lambda a, b: Z[a].corr(Z[b], method='spearman')
print('順位相関: F と気温差', round(r('F', 'dT'), 2), ' 温度傾度と気温差', round(r('grad', 'dT'), 2), ' 風の集まりと気温差', round(r('conv', 'dT'), 2), ' 相関係数(F と気温差)', round(Z.F.corr(Z.dT), 2), '(log F)', round(np.log(Z.F[Z.F > .05]).corr(Z.dT[Z.F > .05]), 2)); print('F≦0', (Z.F <= 0).mean().round(3), 'F<1', (Z.F < 1).mean().round(3), '気温差が負', (Z.dT < 0).mean().round(3), {x: round((Z.F[Z.dT >= 5] >= x).mean(), 3) for x in (.5, 1, 1.5, 2)})
E0 = [-99, .5, 1, 1.5, 2, 3, 5, 10, 999]; NM = ['0.5未満', '0.5〜1', '1〜1.5', '1.5〜2', '2〜3', '3〜5', '5〜10', '10以上']; q = Z.groupby(pd.cut(Z.F, E0, right=False, labels=NM), observed=False).dT; Q = pd.DataFrame(dict(n=q.size(), med=q.median(), lo=q.quantile(.25), hi=q.quantile(.75), p5=q.apply(lambda v: (v >= 5 - 1e-9).mean() * 100))); print(Q.round(1).to_string())
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.family': 'IPAPGothic', 'font.size': 14, 'axes.edgecolor': '#b5b5b5', 'axes.labelcolor': '#191919', 'xtick.color': '#555', 'ytick.color': '#555', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.unicode_minus': False})
fig, (a, b) = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=.2, left=.055, right=.985, top=.8, bottom=.13)); CM = LinearSegmentedColormap.from_list('b', ['#e4effb', '#8fbdf0', '#257de0', '#0d3f7d'])
V = Z[(Z.F >= .1) & (Z.F <= 50) & Z.dT.between(-4, 16)]; h = a.hexbin(V.F, V.dT, xscale='log', gridsize=(46, 30), mincnt=1, cmap=CM, linewidths=.2, edgecolors='white'); a.set_xlim(.1, 50); a.set_ylim(-4, 16)
a.set_yticks([0, 5, 10, 15]); a.set_xticks([.1, .3, 1, 3, 10, 30], ['0.1', '0.3', '1', '3', '10', '30']); a.minorticks_off(); a.axhline(5, color='#666', lw=1.3, ls=(0, (5, 3))); a.text(.107, 5.2, '5 ℃(② の条件)', color='#444', fontsize=13); a.axvline(1, color='#191919', lw=1.6); a.text(1.05, 15.1, 'F = 1(線を引く下限)', color='#191919', fontsize=13)
c = [Z.F[(Z.F >= max(x, .1)) & (Z.F < y)].median() for x, y in zip(E0, E0[1:])]; a.errorbar(c, Q.med, yerr=[Q.med - Q.lo, Q.hi - Q.med], color='#d1480b', ecolor='#d1480b', marker='o', ms=9, mec='white', mew=1.5, lw=2.2, elinewidth=1.8, capsize=0, zorder=5); a.text(c[-1] * 1.12, Q.med.iloc[-1] + .25, '中央値', color='#191919', fontsize=13, bbox=dict(fc='white', ec='none', alpha=.8, pad=1.5), zorder=6)
a.set_xlabel('線と交わる所の F(℃/100 km/時、対数目盛)'); a.set_ylabel('線をはさむ2地点の気温差(暖かい側 − 冷たい側、℃)'); a.set_title(f'1組を1点として数えた分布(順位相関 {r("F", "dT"):.2f})', loc='left', fontsize=15); cb = fig.colorbar(h, ax=a, pad=.015, aspect=35); cb.set_label('組の数', fontsize=12); cb.outline.set_visible(False)
x = np.arange(len(NM)); b.bar(x, Q.p5, width=.72, color=['#b9b9b9' if i < 2 else '#257de0' for i in x]); b.set_xticks(x, NM, fontsize=12); b.set_ylim(0, 85); b.set_yticks([0, 20, 40, 60, 80]); b.grid(axis='y', color='#e6e6e6', lw=.8); b.set_axisbelow(True); b.tick_params(length=0); b.axvline(1.5, color='#191919', lw=1.6); b.text(1.6, 80, 'F = 1', fontsize=13)
for i, v in enumerate(Q.p5): b.text(i, v + 1.2, f'{v:.0f}%', ha='center', fontsize=14, color='#191919')
b.set_xlabel('線と交わる所の F(℃/100 km/時)'); b.set_ylabel('5 ℃以上の組の割合(%)'); b.set_title('F ごとの、5 ℃以上になる割合', loc='left', fontsize=15)
fig.text(.055, .93, 'F が大きい所ほど、線の両側の気温差も大きい。ただし F = 1 で急に変わるわけではない', fontsize=20, color='#191919'); fig.text(.055, .885, f'F の下限を0にして引いた線(351事例の期間中、毎時)と交わる、隣どうしの2地点 {len(Z):,}組。橙 = 中央値と、真ん中の半分が入る幅。F が0.1未満の組({(Z.F < .1).mean():.0%})は左の図の外', fontsize=13, color='#555')
fig.savefig(OUT, dpi=130, facecolor='white'); print(OUT)
