"""大気汚染の常時監視局のどの物質が、前線ラインをはさんで違うかを比べる(試し、2026-12-26、ユーザーの希望)。検出の条件には使わない。
物質: NO2・NO・OX・OX+NO2(NO がオゾンを消しても変わらない合計)・CO・SO2・SPM・PM2.5・NMHC(非メタン炭化水素)・CH4(メタン)。くらべるために気温も。標高200 m以下。
指標(300事例の、線のある時刻ごと):
  差 = 線から5〜30 km の暖気側の平均 − 寒気側の平均(両側5局以上)
  当たる割合 = 寒気側の局1つと暖気側の局1つを任意に選んだとき、全体の差と同じ向きになる割合(同じ値は半分と数える)。50% なら違いなし、100% なら完全に分かれる
  位置 = その物質だけで求めた境目と線のずれ(aeros_check.py と同じ当てはめ。当てはまり R² が0.3以上の時刻)
比べる相手(前線のない日): 街や道路の分布だけで差が出ていないかを見るため、同じ線・同じ時刻を、前後3〜15日のうち一番近い「事例が前後12時間にない日」の値に当てはめる。
出力: <data>/aeros_species.md、<figs>/species.png
使い方: aeros_check.py と同じ引数"""
import sys, pickle
from multiprocessing import get_context
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import aeros_check as AC, kanto_grid as K
from scipy.stats import rankdata
NM = {'TEMP': ('気温', '℃'), 'OX': ('OX(ほぼオゾン)', 'ppb'), 'NO2': ('NO2(二酸化窒素)', 'ppb'), 'PO': ('OX + NO2', 'ppb'), 'NO': ('NO(一酸化窒素)', 'ppb'), 'CO': ('CO(一酸化炭素)', 'ppm'), 'NMHC': ('非メタン炭化水素', 'ppmC'), 'CH4': ('メタン', 'ppmC'), 'SPM': ('SPM(細かいちり)', 'μg/m³'), 'PM25': ('PM2.5', 'μg/m³'), 'SO2': ('SO2(二酸化硫黄)', 'ppb')}
ED = np.arange(-60, 61, 5); SG = {k: -1 for k in NM} | {'TEMP': 1, 'OX': 1, 'PO': 1}


def setup(ap):
    global X, P
    AC.setup(ap); Q = pd.read_pickle(ap); S = AC.S; X = {k: Q[k] for k in NM if k != 'PO'}; c = X['OX'].columns.intersection(X['NO2'].columns); X['PO'] = X['OX'][c] + X['NO2'][c]
    X = {k: ((x + x.shift(-1)) / 2)[[c for c in x.columns if c in S.index]] for k, x in X.items()}; P = {k: np.c_[(S.lon[x.columns] - 140) * K.KX, (S.lat[x.columns] - 36) * K.KY] for k, x in X.items()}


def met(k, d, v):
    ok = np.isfinite(d) & np.isfinite(v) & (abs(d) <= 60); d, v = d[ok], v[ok]; w, c = v[(d > 5) & (d <= 30)], v[(d < -5) & (d >= -30)]; r = [np.nan] * 2
    if len(w) >= 5 and len(c) >= 5: a = (rankdata(np.r_[w, c])[:len(w)].sum() - len(w) * (len(w) + 1) / 2) / len(w) / len(c); r = [w.mean() - c.mean(), a]
    b = np.digitize(d, ED); h = [np.nan if len(v) < 10 or not (b == j).any() else v[b == j].mean() - v.mean() for j in range(1, len(ED))]; return r, h


def one(a):
    i, t, t2 = a; _, L = AC.fields(t); o = {}
    if not L: return o
    for k in X:
        d = AC.dist(L[0], P[k]); v = X[k].loc[t].values; r, h = met(k, d, v); r0, h0 = met(k, d, X[k].loc[t2].values) if t2 is not None else ([np.nan] * 2, [np.nan] * (len(ED) - 1)); z = np.isfinite(d) & np.isfinite(v) & (abs(d) <= 40); off = np.nan
        if (d[z] > 0).sum() >= 5 and (d[z] < 0).sum() >= 5 and np.ptp(v[z]) > 0:
            b = AC.fit(d[z], SG[k] * v[z]); off = b[1] if b and 1 - b[0] / ((v[z] - v[z].mean()) ** 2).sum() >= .3 else np.nan
        o[k] = (*r, *r0, off, z.sum(), h, h0)
    return o


if __name__ == '__main__':
    R = []; ev = [(pd.Timestamp(e['start']) - pd.Timedelta('12h'), pd.Timestamp(e['start']) + pd.Timedelta(hours=e['dur'] + 11)) for e in AC.EA]; bad = lambda t: any(a <= t <= b for a, b in ev)
    for ap in AC.APS:
        setup(ap); I = X['TEMP'].index
        def ctl(t):
            for n in range(3, 16):
                for s in (n, -n):
                    q = t + pd.Timedelta(days=s)
                    if I[0] <= q < I[-1] and q.month in (11, 12, 1, 2, 3) and not bad(q): return q
        J = [(e['id'], t, ctl(t)) for e in AC.EV for t in pd.date_range(e['start'], periods=e['dur'], freq='h')]
        with get_context('fork').Pool(4) as p: R += p.map(one, J, chunksize=8)
        print(ap[-9:], len(J), flush=True)
    md = ['# 監視局のどの物質が前線をはさんで違うか(300事例、16冬)', '', '| 物質 | 単位 | 時刻数 | 差(暖気側−寒気側)の中央値 | 当たる割合 | 前線のない日の差 | 前線のない日の当たる割合 | 境目が求まる時刻 | 線とのずれの中央値 km | 10 km以内 |', '|---|---|---|---|---|---|---|---|---|---|']; H = {}
    for k, (n, u) in NM.items():
        q = [r[k] for r in R if k in r]; a = np.array([x[:6] for x in q], float); s = SG[k]; hit = lambda z: (z if s > 0 else 1 - z); m = np.isfinite(a[:, 0]); f = np.isfinite(a[:, 4]); nf = (a[:, 5] >= 10).sum()
        md.append(f'| {n} | {u} | {m.sum()} | {np.nanmedian(a[:, 0]):+.3g} | {np.nanmean(hit(a[:, 1])) * 100:.0f}% | {np.nanmedian(a[:, 2]):+.3g} | {np.nanmean(hit(a[:, 3])) * 100:.0f}% | {f.sum()}({f.sum() / nf * 100:.0f}%) | {np.nanmedian(abs(a[:, 4])):.0f} | {(abs(a[f, 4]) <= 10).mean() * 100:.0f}% |'); H[k] = [np.nanmean(np.array([x[j] for x in q], float), axis=0) for j in (6, 7)]
    open(f'{AC.D}/aeros_species.md', 'w').write('\n'.join(md) + '\n'); print('\n'.join(md))
    plt.rcParams.update({'font.family': 'IPAGothic', 'font.size': 16}); INK = '#14213D'; mid = (ED[:-1] + ED[1:]) / 2; fig, ax = plt.subplots(3, 4, figsize=(22, 14.5), gridspec_kw=dict(wspace=.22, hspace=.34, left=.035, right=.99, top=.955, bottom=.065)); ax = ax.ravel()
    for a, (k, (n, u)) in zip(ax, NM.items()):
        a.plot(mid, H[k][1], color='#8A94A0', lw=3, ls='--'); a.plot(mid, H[k][0], color='#5B6470' if k == 'SO2' else '#B9471A' if SG[k] > 0 else '#2F5D8A', lw=4.5); a.axvline(0, color='black', lw=4); a.set_title(f'{n} [{u}]', color=INK, fontsize=20); a.grid(alpha=.3); a.set_xlim(-60, 60); a.set_xlabel('前線ラインからの距離 [km]')
    a = ax[-1]; a.axis('off')
    for y, c, ls, t in ((.9, '#B9471A', '-', '暖気側で高いもの'), (.78, '#2F5D8A', '-', '寒気側で高いもの'), (.66, '#5B6470', '-', 'はっきりした違いがないもの'), (.54, '#8A94A0', '--', '前線のない日(比べる相手)'), (.42, 'black', '-', '前線ラインの位置')): a.plot([.02, .15], [y, y], color=c, ls=ls, lw=4.5, transform=a.transAxes); a.text(.19, y, t, va='center', transform=a.transAxes, fontsize=18)
    a.text(.02, .2, '横軸: 左が寒気側、右が暖気側\n縦軸: 各時刻の平均との差', va='center', transform=a.transAxes, fontsize=17); fig.savefig(f'{AC.FG}/species.png', dpi=75, facecolor='white')
