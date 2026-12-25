"""アメダスだけで引いた前線ラインの位置を、大気汚染の常時監視局(アメダスとは別の観測)の気温・風・濃度で確かめる(試し、2026-12-25、ユーザーの発案)。検出の条件には使わない。
対象: 採用した300事例のうち、監視局のデータがある冬の事例の全時刻。監視局は標高200 m以下。値は正時をはさむ2時間の平均(aeros_load.py を参照)。
距離: 前線ライン(両端を除く)に一番近い点からの距離。暖かい側が正。線の端より外の局は使わない。
位置のずれ: 時刻ごとに、線から40 km以内の監視局の気温に「寒気側の一定値 → 直線で上がる → 暖気側の一定値」の形(tanh、幅は3〜20 kmから選ぶ)を当てはめ、一番急な所の距離を求める。両側に5局以上、気温の段差が2 ℃以上の時刻だけ。
  癖の確かめ: 距離をわざと15 kmずらして同じ計算をし、答えが15 km動くか(0 kmに引き寄せられないか)を見る。NO2・OX の濃度でも同じ計算をする(段差10 ppb以上)。
出力: <figs>/no168_maps.png、<figs>/composite.png、<data>/aeros_check.md
使い方: python3 aeros_check.py <hourly.pkl> <stations.csv> <data> <viewer> <標高タイル> <figs> <aeros_load の出力.pkl ...>(年度ごと。1枚目の地図は2017年度があるときだけ)"""
import sys, json, pickle
from multiprocessing import get_context
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import kanto_grid as K, kanto_front_line as FL, kanto_profile_runs as PR
from kanto_common import load_stations
HP, SPT, D, VW, DEM, FG = sys.argv[1:7]; APS = sys.argv[7:]; H1 = pd.Timedelta('1h'); TH = [PR.threshold(D)]; EA = [e for e in json.load(open(f'{VW}/events.json'))['events'] if 1 <= e['id'] <= 300]
st = load_stations(SPT); A0 = pickle.load(open(HP, 'rb')); N = [n for n in st if n in A0]; A0 = {n: A0[n][~A0[n].index.duplicated()][['temp', 'ws', 'wd']] for n in N}; xy = K.station_xy(st, N); mask = K.make_mask(xy)


def setup(ap):  # 1つの年度の監視局の値(X)・位置(P)、その冬のアメダス(A)と事例(EV)
    global S, X, P, A, EV
    Q = pd.read_pickle(ap); S = Q['st']; S = S[S.alt.fillna(0) <= 200]; W0, W1 = Q['TEMP'].index.min(), Q['TEMP'].index.max(); y = W0.year; A = {n: A0[n].loc[f'{y}-10-31':f'{y + 1}-04-02'] for n in N}
    EV = [e for e in EA if pd.Timestamp(f'{y}-10-31') < pd.Timestamp(e['start']) < W1]; r = np.radians((Q['WD'].where(Q['WD'] <= 16) * 22.5)); ws = Q['WS']; calm = Q['WD'] == 17
    X = {k: Q[k].clip(lower=0) if k != 'TEMP' else Q[k] for k in ('TEMP', 'NO2', 'SPM', 'OX')}; X['U'], X['V'] = (-ws * np.sin(r)).where(~calm, 0), (-ws * np.cos(r)).where(~calm, 0)
    X = {k: ((x + x.shift(-1)) / 2)[[c for c in x.columns if c in S.index and np.isfinite(S.lat[c])]] for k, x in X.items()}; P = {k: np.c_[(S.lon[x.columns] - 140) * K.KX, (S.lat[x.columns] - 36) * K.KY] for k, x in X.items()}


def fields(t):
    g = lambda q: np.array([A[n][q].get(t, np.nan) for n in N], float); w = np.radians(g('wd')); s = g('ws'); T, V, U = g('temp'), np.where(s == 0, 0, -s * np.cos(w)), np.where(s == 0, 0, -s * np.sin(w)); F = [K.interp(xy, q, mask) for q in (T, V, U)]; return F, FL.lines(*F, TH)


def dist(m, p):
    q, n = m['xy'], m['wn']; d = np.hypot(p[:, None, 0] - q[None, :, 0], p[:, None, 1] - q[None, :, 1]); j = d.argmin(1); s = np.sign(((p - q[j]) * n[j]).sum(1)); return np.where((j > 1) & (j < len(q) - 2), d.min(1) * s, np.nan)


def fit(x, y):
    b = None
    for w in (3, 5, 8, 12, 20):
        for c in np.arange(-30, 30.1, 1):
            z = np.c_[np.ones(len(x)), np.tanh((x - c) / w)]; q, *_ = np.linalg.lstsq(z, y, rcond=None); e = ((z @ q - y) ** 2).sum()
            if q[1] > 0 and (b is None or e < b[0]): b = (e, c, w, 2 * q[1])
    return b


def one(a):
    i, t = a; F, L = fields(t); o = []; f = None
    f = {}
    if not L: return o, f
    m = L[0]
    for k in X:
        if t not in X[k].index: continue
        d = dist(m, P[k]); v = X[k].loc[t].values; ok = np.isfinite(d) & np.isfinite(v) & (abs(d) <= 60); o.append((k, d[ok], v[ok]))
        for nm, sh, sg in {'TEMP': (('TEMP', 0, 1), ('p15', 15, 1), ('m15', -15, 1)), 'NO2': (('NO2', 0, -1),), 'OX': (('OX', 0, 1),)}.get(k, ()):
            e = d + sh; z = np.isfinite(e) & np.isfinite(v) & (abs(e) <= 40)
            if (e[z] > 0).sum() >= 5 and (e[z] < 0).sum() >= 5:
                b = fit(e[z], sg * v[z])
                if b: f[nm] = (i, t, z.sum(), *b[1:], 1 - b[0] / ((v[z] - v[z].mean()) ** 2).sum(), float(m['lat']))
    return o, f


if __name__ == '__main__':
    R, nj, EE, nst = [], 0, [], []
    for ap in APS:
        setup(ap); J = [(e['id'], t) for e in EV for t in pd.date_range(e['start'], periods=e['dur'], freq='h')]; EE += EV; nj += len(J); nst.append(X['TEMP'].shape[1]); print(ap[-9:], len(EV), '事例', len(J), '時刻', flush=True)
        with get_context('fork').Pool(4) as p: R += p.map(one, J, chunksize=8)
        if ap.endswith('2017.pkl'): keep = (X, S, A)
    G = {k: pd.DataFrame([x[1][k] for x in R if k in x[1]], columns=['id', 't', 'n', 'off', 'w', 'jump', 'r2', 'lat']) for k in ('TEMP', 'p15', 'm15', 'NO2', 'OX')}; f = G['TEMP']; g = f[f.jump >= 2]; ed = np.arange(-60, 61, 5); C = {}
    for k in X:  # 時刻ごとに、その時刻の範囲内の平均を引いてから平均する(濃度・気温の日による違いを消す)
        q = pd.concat([pd.DataFrame(dict(b=np.digitize(d, ed), v=v - (v.mean() if k not in 'UV' else 0), i=j)) for j, (o, _) in enumerate(R) for kk, d, v in o if kk == k and len(v) >= 10]); h = q.groupby(['i', 'b']).v.mean().unstack(); C[k] = h.reindex(columns=range(1, len(ed)))
    md = ['# 大気汚染の常時監視局で、前線ラインの位置を確かめた結果', '', f'- 対象 {len(EE)}事例({len(APS)}冬、No.{EE[0]["id"]}〜{EE[-1]["id"]})、線のある時刻 {sum(bool(x[0]) for x in R)} / {nj}。気温の局 {min(nst)}〜{max(nst)}(標高200 m以下)', f'- 位置のずれを求められた時刻 {len(g)}(両側5局以上・段差2 ℃以上。段差の条件の前は {len(f)})',
          f'- ずれ(監視局の気温が一番急な所 − アメダスの線、暖かい側が正) 中央値 {g.off.median():+.0f} km、絶対値の中央値 {g.off.abs().median():.0f} km、5 km以内 {(g.off.abs() <= 5).mean() * 100:.0f}%、10 km以内 {(g.off.abs() <= 10).mean() * 100:.0f}%、20 km以内 {(g.off.abs() <= 20).mean() * 100:.0f}%', f'- 段差の中央値 {g.jump.median():.1f} ℃、当てはまり R² の中央値 {g.r2.median():.2f}'] + [f'- {n}: {len(x)} 時刻、ずれの中央値 {x.off.median():+.0f} km、絶対値の中央値 {x.off.abs().median():.0f} km、10 km以内 {(x.off.abs() <= 10).mean() * 100:.0f}%' for n, x in (('線を15 kmずらした場合(+)', G['p15'][G['p15'].jump >= 2]), ('線を15 kmずらした場合(−)', G['m15'][G['m15'].jump >= 2]), ('NO2 で求めた位置', G['NO2'][G['NO2'].jump >= 10]), ('OX で求めた位置', G['OX'][G['OX'].jump >= 10]))] + ['', '| 事例 | 時刻数 | ずれの中央値 km | 絶対値の中央値 km | 段差 ℃ |', '|---|---|---|---|---|'] + [f'| {i} | {len(x)} | {x.off.median():+.0f} | {x.off.abs().median():.0f} | {x.jump.median():.1f} |' for i, x in g.groupby('id')]
    mid = (ed[:-1] + ed[1:]) / 2; md += ['', '| 線からの距離 km(暖かい側が正) | ' + ' | '.join(X) + ' |', '|' + '---|' * (len(X) + 1)] + [f'| {ed[j]}〜{ed[j + 1]} | ' + ' | '.join(f'{C[k].iloc[:, j].mean():.1f}' for k in X) + ' |' for j in range(len(mid))]
    open(f'{D}/aeros_check.md', 'w').write('\n'.join(md) + '\n'); print('\n'.join(md))
    from kanto_dem import load_dem
    plt.rcParams.update({'font.family': 'IPAGothic', 'font.size': 17}); INK = '#14213D'
    fig, ax = plt.subplots(1, 4, figsize=(24, 6.4), gridspec_kw=dict(wspace=.24, left=.035, right=.995, top=.87, bottom=.14))
    for a, ks, ti, un in ((ax[0], (('TEMP', '#B9471A', '気温'),), '気温', '℃'), (ax[1], (('NO2', '#6B4E9B', 'NO2(二酸化窒素)'), ('OX', '#2E7D5B', 'OX(ほぼオゾン)')), 'NO2とOX', 'ppb'), (ax[2], (('V', '#2F5D8A', '南風成分'),), '南風成分', 'm/s')):
        for k, c, lb in ks:
            m, n = C[k].mean(), C[k].notna().sum(); a.plot(mid, m.values, color=c, lw=4); a.text(-57, 8 if k == 'NO2' else -11.5, lb, color=c) if len(ks) > 1 else None
        a.axvline(0, color='black', lw=5); a.set_title(f'{ti} [{un}]' + ('(各時刻の平均との差)' if ti != '南風成分' else ''), color=INK); a.set_xlabel('前線ラインからの距離 [km]\n← 寒気側      暖気側 →'); a.grid(alpha=.3); a.set_xlim(-60, 60)
    a = ax[3]; a.hist(g.off, bins=np.arange(-31, 32, 2), color='#9FB3C8', edgecolor='white'); a.axvline(0, color='black', lw=5); a.set_title(f'気温が一番急な所と線のずれ({len(g)}時刻)', color=INK); a.set_xlabel('ずれ [km]\n← 寒気側      暖気側 →'); a.set_ylabel('時刻の数'); a.grid(alpha=.3, axis='y'); fig.savefig(f'{FG}/composite.png', dpi=75, facecolor='white'); plt.close(fig)
    if not any(a.endswith('2017.pkl') for a in APS): sys.exit()
    X, S, A = keep
    Z, sea, px, py = load_dem(VW, DEM); bg = matplotlib.colors.ListedColormap(['#F3F1EA', '#DCE8F2']); fig, ax = plt.subplots(3, 3, figsize=(20, 20.5), gridspec_kw=dict(wspace=.03, hspace=.04, left=.05, right=.91, top=.96, bottom=.005)); V = (('TEMP', '気温と風', '℃', 'RdYlBu_r', 6, 18), ('NO2', 'NO2(二酸化窒素)', 'ppb', 'Purples', 0, 50), ('OX', 'OX(ほぼオゾン)', 'ppb', 'YlGn', 0, 45))
    for j, h in enumerate((0, 3, 6)):
        t = pd.Timestamp('2018-03-09') + h * H1; _, L = fields(t)
        for i, (k, ti, un, cm, lo, hi) in enumerate(V):
            a = ax[i, j]; a.imshow(sea, cmap=bg, interpolation='nearest'); a.contour(sea, levels=[.5], colors='#5C6B7A', linewidths=.8); v = X[k].loc[t]; c = [k_ for k_ in v.index if v[k_] == v[k_]]; im = a.scatter(px(S.lon[c].values), py(S.lat[c].values), c=v[c].values, cmap=cm, vmin=lo, vmax=hi, s=95, edgecolors='#4A5563', linewidths=.6, zorder=3)
            if i == 0: u, w = X['U'].loc[t], X['V'].loc[t]; c = [q for q in u.index if u[q] == u[q]][::3]; a.quiver(px(S.lon[c].values), py(S.lat[c].values), u[c].values, w[c].values, scale=170, width=.003, color='#22303F', zorder=4); a.set_title(f'3月9日 {h}時', fontsize=25, color=INK)
            for m in L: a.plot([px(q / K.KX + 140) for q in m['xy'][:, 0]], [py(q / K.KY + 36) for q in m['xy'][:, 1]], color='black', lw=5, zorder=5)
            a.set_xticks([]); a.set_yticks([]); a.set_xlim(px(138.95), px(141.0)); a.set_ylim(py(34.88), py(36.75))
            if j == 0: a.set_ylabel(ti, fontsize=25, color=INK)
            if j == 2: b = a.get_position(); q = fig.colorbar(im, cax=fig.add_axes([.92, b.y0 + .03, .013, b.height - .06])); q.set_label(un, fontsize=20)
    fig.savefig(f'{FG}/no168_maps.png', dpi=70, facecolor='white')
