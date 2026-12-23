"""今の条件(275事例)と、藤部さんの条件(316事例。1992年の海からの風に、1990年の北東の風を足したもの。kanto_fujibe_event_list.py)を見比べる(試し。2026-12-23、ユーザーの希望)。
線の引き方は同じ(前線形成関数)。違うのは、どの時刻を局地前線とみなすか。
出力 <out>: compare_events.csv(id = 試行ビューアの番号、a0・a1 = 今の条件の期間、b0・b1 = 藤部さんの条件の期間、why = 片方だけになる理由)、compare_hours.csv.gz(毎時の条件の○×。1/0、観測なしは空)、
      <図> compare_fujibe_maps.png、compare_fujibe_stats.png
使い方(2_kanto_front/scripts で): PYTHONPATH=. python3 <このファイル> <hourly.pkl> <今の data> <藤部の data> <viewer> <標高タイル> <全時刻の線 lines_all_hours.csv.gz> <out> <図のフォルダ>"""
import sys, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import kanto_grid as K, kanto_profile_events as PE
from kanto_dem import load_dem
import kanto_profile_runs as PR
from kanto_common import load_stations
from kanto_profile_runs import flags
from kanto_profile_eval import events
plt.rcParams['font.family'] = 'IPAGothic'; PK, D, F, VW, DEM, LN, O, FG = sys.argv[1:9]; one = pd.Timedelta('1h')
A = pickle.load(open(PK, 'rb')); f = flags(D); I = f.index; g = lambda n: A[n][~A[n].index.duplicated()].reindex(I); C, T = g('銚子'), g('館山'); rng = lambda w, a, b: ((w - a) % 360) <= ((b - a) % 360)
R = pd.read_csv(LN, parse_dates=['t']); L = {k: I.isin(R.t[PE.LINE[k](R)]) for k in '南東'}
dc, dt = rng(C.wd, 22.5, 225), rng(T.wd, 90, 247.5); cho, tat = (C.ws >= 5) & dc, (T.ws >= 5) & dt; b01 = lambda x, ok: x.astype(float).where(ok)
H = pd.DataFrame(dict(line=(L['南'] | L['東']).astype(int), lineS=L['南'].astype(int), sfc=b01(~(f.sfc >= 1) & ~(f.sfcu <= -1), f.sfc.notna()), kum=b01(f.kum >= 1, f.kum.notna()), tat2=b01(f.sea_s, T.ws.notna()), cho5=b01(cho, C.ws.notna()), tat5=b01(tat, T.ws.notna())), index=I)
X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); N = X[X.excluded.isna()]; E = pd.read_csv(f'{F}/fujibe_events.csv', parse_dates=['start', 'end']).fillna('')
on = lambda G: np.logical_or.reduce([(I >= a) & (I <= b) for a, b in zip(G.start, G.end)]); a, b = on(N), on(E); H['now'] = a.astype(int); H['fuj'] = b.astype(int)
print(f'期間の時間数: 今 {a.sum()}、藤部 {b.sum()}、両方 {(a & b).sum()}(今の{(a & b).sum() / a.sum() * 100:.0f}%、藤部の{(a & b).sum() / b.sum() * 100:.0f}%)')
sh = lambda x: f'{int(np.nansum(x))}/{len(x)}時間'


OUT = (I >= PE.GAP[0]) & (I <= PE.GAP[1]); CAND = {k: events(PE.shape_ok(f).values & L[k] & ~OUT, I, PE.DUR) for k in '南東'}   # 毎時の条件だけで選んだ事例


def why_now(s, e, bad):
    """藤部さんの条件だけで見つかる事例が、今の条件に入らない理由(最初に引っかかるもの)"""
    if bad: return '天気図などの判定で外した'
    if s <= PE.GAP[1] and e >= PE.GAP[0]: return '上空の観測がない期間'
    q = [(k, x) for k in '南東' for x in CAND[k].itertuples() if x.start <= e and x.end >= s]
    if not q:
        z = H.loc[s:e]; n1, n2 = (z.sfc == 0).sum(), (z.kum == 0).sum()
        if n1 == 0 and n2 == 0: return '線の型がそろわず6時間続かない'
        return '熊谷の地上に海からの風がある' if n1 >= n2 else '熊谷の上空に南風がない'
    q2 = [(k, x) for k, x in q if not MISS[x.start:x.end].mean() > PE.MISS_MAX]
    if not q2: return '上空の観測の抜けが多い'
    q3 = [(k, x) for k, x in q2 if PE.cold_types(D, f, pd.DataFrame([dict(start=x.start, end=x.end)]), k).ctype[0] != 2]
    if not q3: return '総観規模の前線の形'
    return '館山の風が弱いか北寄り' if all(k == '南' and f.sea_s[x.start:x.end].mean() < PE.SEA_SHARE for k, x in q3) else '不明'


MISS = PE.missing(D)


def why_fuj(s, e):
    """今の条件だけで見つかる事例が、藤部さんの条件に入らない理由"""
    z = H.loc[s:e]; w = (z.cho5 == 1) | (z.tat5 == 1)
    if len(events(((cho | tat).values & (H.line == 1).values)[I.slice_indexer(s, e)], I[I.slice_indexer(s, e)], 6)): return '総観規模の前線の形'
    d = (dc & (C.ws >= 1))[s:e] | (dt & (T.ws >= 1))[s:e]; n = (~w).sum(); weak = (~w & d).sum()   # 風がない時刻のうち、向きは合うが弱い / 向きが合わない
    return '海からの風が5 m/sより弱い' if weak >= n / 2 else '銚子も館山も海からの風でない(北・西寄りなど)'


J = []
for r in E.itertuples():
    n = N[N.event.isin([int(x) for x in str(r.now).split(';') if x])]; J.append(dict(id=r.event, kind='両方' if len(n) else '藤部だけ', a0=n.start.min() if len(n) else None, a1=n.end.max() if len(n) else None, b0=r.start, b1=r.end, why='' if len(n) else why_now(r.start, r.end, r.why != '')))
for i in pd.read_csv(f'{F}/fujibe_lost.csv').event: r = N[N.event == i].iloc[0]; J.append(dict(id=i, kind='今だけ', a0=r.start, a1=r.end, b0=None, b1=None, why=why_fuj(r.start, r.end)))
J = pd.DataFrame(J); J.to_csv(f'{O}/compare_events.csv', index=False); H.to_csv(f'{O}/compare_hours.csv.gz'); print(J.groupby(['kind', 'why']).size().to_string())

# 図1 地図。今の条件の線の表(profile_runs)にない時刻の線は、ここで計算して足す
t0, off, cells, sel = PE.front_lines(D); have = set(pd.read_csv(f'{D}/profile_runs.csv.gz', usecols=['t'], parse_dates=['t']).t); NC = len(K.LAT) * len(K.LON); W = {}
for t, q in zip(t0, sel): W.setdefault(pd.Timestamp(t), []).append(cells[off[q]:off[q + 1]])
need = I[on(E) & I.isin(R.t) & ~I.isin(list(have))]; S = load_stations(f'{D}/kanto_amedas_stations_alt200.csv'); NM = [n for n in S if n in A]; PR.xy = K.station_xy(S, NM); PR.mask = K.make_mask(PR.xy); h = lambda k: np.array([A[n][k][~A[n].index.duplicated()].reindex(need).values for n in NM]).T; PR.T, ws, wd = h('temp'), h('ws'), np.radians(h('wd'))
PR.H = need; PR.Vs, PR.Us = np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd)); PR.THR = [PR.threshold(D, p) for p in PR.PCT]
with Pool(4) as p: Z = [x for r in p.imap(PR.one, range(len(need)), chunksize=16) for x in r]
z = pd.DataFrame([x[:11] for x in Z], columns=['t', 'pct', 'ty', 'len', 'G', 'dv', 'de', 'lat', 'lon', 'nx', 'ny']); ok = (z.pct == PE.PCT) & (z.len >= PE.L_MIN) & np.logical_or.reduce([PE.LINE[k](z) for k in PE.LINE])
for i in np.flatnonzero(ok): W.setdefault(z.t[i], []).append(Z[i][11])
print('足した時刻', len(need), '線のある時刻が欠けていない:', all(x in W for x in I[on(E) & (H.line == 1)]))


def count(G):
    M = np.zeros((len(G), NC), np.int16)
    for i, (s, e) in enumerate(zip(G.start, G.end)):
        for x in pd.date_range(s, e, freq='h'):
            for c in W.get(x, []): M[i, c] = 1
    return M.sum(0).reshape(len(K.LAT), len(K.LON))
ca, cb_ = count(N), count(E); on_ = (ca >= 5) | (cb_ >= 5); print('地図の相関', round(np.corrcoef(ca[on_], cb_[on_])[0, 1], 2)); la = np.repeat(K.LAT[:, None], len(K.LON), 1)
for n, c in (('今', ca), ('藤部', cb_)): i = np.unravel_index(c.argmax(), c.shape); print(n, '最大', c.max(), K.LAT[i[0]].round(2), K.LON[i[1]].round(2), '35.8°以南', round(c[la <= 35.8 + 1e-6].sum() / c.sum() * 100))
dem, sea, px, py = load_dem(VW, DEM); fig, ax = plt.subplots(1, 3, figsize=(18, 7.4), layout='constrained'); v = max(ca.max(), cb_.max()); dmx = np.abs(cb_ - ca)[on_].max()
for x, c, tt, cm, nr, lab in ((ax[0], ca, f'今の条件({len(N)}事例)', 'YlOrRd', plt.Normalize(0, v), '事例数'), (ax[1], cb_, f'藤部さんの条件({len(E)}事例)', 'YlOrRd', plt.Normalize(0, v), '事例数'), (ax[2], cb_ - ca, '差(藤部さん − 今)', 'RdBu_r', plt.Normalize(-dmx, dmx), '事例数の差(赤 = 藤部さんが多い)')):
    x.imshow(sea.astype(float), cmap=ListedColormap(['#F6F4EE', '#D3E4F2']), extent=(0, dem.shape[1], dem.shape[0], 0), interpolation='nearest'); cmap = plt.get_cmap(cm)
    for i, j in zip(*np.nonzero(on_ if x is ax[2] else c >= 5)):
        xa, xb, ya, yb = px(K.LON[j] - .025), px(K.LON[j] + .025), py(K.LAT[i] + .025), py(K.LAT[i] - .025); x.add_patch(plt.Rectangle((xa, ya), xb - xa, yb - ya, color=cmap(nr(c[i, j])), alpha=.9, lw=0))
    x.contour(sea.astype(float), levels=[.5], colors='#14213D', linewidths=1.1); x.contour(np.where(sea, -1, np.nan_to_num(dem, nan=0)), levels=[200], colors='#A69468', linewidths=.8)
    x.set_xlim(px(138.95), px(140.95)); x.set_ylim(min(py(34.85), dem.shape[0]), py(36.8)); x.set_xticks([]); x.set_yticks([]); x.set_title(tt, fontsize=22); q = fig.colorbar(plt.cm.ScalarMappable(nr, cmap), ax=x, orientation='horizontal', shrink=.8, pad=.02); q.set_label(lab, fontsize=16); q.ax.tick_params(labelsize=14)
fig.savefig(f'{FG}/compare_fujibe_maps.png', dpi=100, facecolor='white'); plt.close(fig)

# 図2 月・開始時刻・速さ
c1, c2 = '#2a78d6', '#eb6834'; m = [11, 12, 1, 2, 3]; fig, ax = plt.subplots(1, 3, figsize=(18, 5), layout='constrained'); sp = {}
for n, d_ in (('今', D), ('藤部', F)):
    s = pd.read_csv(f'{d_}/speed_hourly.csv', parse_dates=['t']); s = s[s.speed.notna()].sort_values(['event', 't']); s = s[s.event.isin(N.event if n == '今' else E.event)]; w = s.groupby('event').speed.transform(lambda x: x.rolling(3, center=True, min_periods=2).mean()).dropna(); sp[n] = [(w.abs() < 2).mean(), (w >= 2).mean(), (w <= -2).mean()]
Q = [('月ごとの事例数(16冬の合計)', [f'{i}月' for i in m], *[[(G.start.dt.month == i).sum() for i in m] for G in (N, E)]), ('始まる時刻(%)', [f'{3 * i}時〜' for i in range(8)], *[np.bincount(G.start.dt.hour // 3, minlength=8) / len(G) * 100 for G in (N, E)]), ('前線の動き(時間の割合、%)', ['ほぼ停止\n(2 km/h未満)', '冷たい側へ\n進む', '暖かい側へ\n戻る'], *[np.array(sp[n]) * 100 for n in ('今', '藤部')])]
for x, (tt, lb, p, q) in zip(ax, Q):
    k = np.arange(len(lb))
    for dx, y, c, n in ((-.2, p, c1, f'今の条件({len(N)})'), (.2, q, c2, f'藤部さんの条件({len(E)})')):
        x.bar(k + dx, y, .37, color=c, label=n)
        for i, z in zip(k, y): x.text(i + dx, z + max(max(p), max(q)) * .015, f'{z:.0f}', ha='center', fontsize=13, color='#333')
    x.set_xticks(k, lb, fontsize=13); x.set_title(tt, fontsize=19); x.set_yticks([]); x.spines[['top', 'right', 'left']].set_visible(False); print(tt, np.round(p), np.round(q))
ax[0].legend(frameon=False, fontsize=15); fig.savefig(f'{FG}/compare_fujibe_stats.png', dpi=100, facecolor='white')
