"""線がまたぐ隣どうしの組の気温差の図(2026-12-30、ユーザーの指摘 No.1 2009-11-04 18時。案、採用していない)。左の列 = 今の線、右の列 = 案(まわり20 kmの、F で重みを付けた平均気温と、観測値を通る気温が同じ所。線に沿って10 kmでならす)。またぐ組の線の色: 赤 = 5 ℃以上、橙 = 1〜5 ℃、青 = 1 ℃未満か逆向き。
2つ目以降の時刻は、確認済みの事例で今の線が1 ℃未満の組をまたぐ時刻から、番号順に等間隔に選ぶ。使い方: python3 explain_edge_cut.py <hourly.pkl> <地点.csv> <data> <出力.png>"""
import sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.family': 'IPAGothic', 'font.size': 14})
import kanto_grid as K, kanto_front_line as FL, kanto_strong_lines as SL, kanto_region_line_test as RT, kanto_region_mean_test as RM, kanto_edge_cut_line_test as EC, kanto_gradient_line_test as GL
X = pd.read_csv(f'{sys.argv[3]}/event_exclusions.csv', parse_dates=['start', 'end']); X = X[X.excluded.isna() & X.label.notna()]; t1 = pd.Timestamp('2009-11-04 18:00'); H = pd.DatetimeIndex(sorted({t1} | {t for a, b in zip(X.start, X.end) for t in pd.date_range(a, b, freq='h')}))
G = GL.setup(sys.argv[1], sys.argv[2], H); N = G['N']; RT.C = dict(xy=G['xy'], mask=G['mask'], **{k: G[k].astype(float) for k in 'TVU'}); RT.A, RT.B, RT.DS, RT.H, RT.PK = G['A'], G['B'], G['DS'], H, FL.picks(sys.argv[3]); EC.edge_setup(); KS = ('今', '平均20(観測値)')
def one(i): r = EC.lines(i); return r and {k: (r[3][k], EC.crossed(i, r[3][k], r[0])) for k in KS if r[3][k] is not None} | {'p': r[1]}
if __name__ == '__main__':
    from multiprocessing import Pool
    with Pool(3) as p: R = p.map(one, range(len(H)), chunksize=10)
    J = [i for i, r in enumerate(R) if r and all(k in r for k in KS) and (np.abs(r['今'][1][0]) < 1).any() and H[i] != t1]; print('今の線が1 ℃未満の組をまたぐ時刻', len(J), '/', sum(bool(r) for r in R)); TS = [H.get_loc(t1)] + [J[k] for k in np.linspace(0, len(J) - 1, 4).round().astype(int)[1:3]]
    i = TS[0]; [print(k, [(N[a], N[b], round(float(abs(v)), 1)) for a, b, v in zip(G['A'][s], G['B'][s], d)]) for k in KS if k in R[i] for d, _, s in [R[i][k][1]]]
    fig, ax = plt.subplots(2, 3, figsize=(20, 14.4)); xy = G['xy']
    for c, i in enumerate(TS):
        for r, k in enumerate(KS):
            a = ax[r, c]; q, (v, _, s) = R[i][k]; a.pcolormesh(K.GX, K.GY, np.ma.masked_less(np.ma.masked_invalid(R[i]['p']['H']), FL.FMIN), cmap='Purples', vmin=-4, vmax=22)
            for x, y, z in zip(G['A'][s], G['B'][s], v): co = '#d0021b' if z >= 5 else '#e08a00' if z >= 1 else '#1f6fd0'; a.plot(*xy[[x, y]].T, color=co, lw=3.5, zorder=4)
            a.plot(*q.T, color='w', lw=7, zorder=5); a.plot(*q.T, color='k', lw=4.5, zorder=6); m = q.mean(0); cx, cy = np.clip(m[0], -25, 25), np.clip(m[1], -45, 20)
            for n, (x, y), T in zip(N, xy, RT.C['T'][i]): a.text(x, y, f'{T:.1f}' if c or n not in ('千葉', '佐倉', '茂原') else f'{n}\n{T:.1f}', ha='center', va='center', fontsize=12, clip_on=True, zorder=7, bbox=dict(boxstyle='round,pad=.12', fc='w', ec='#888', lw=.6, alpha=.9)) if np.isfinite(T) else None
            a.set(xlim=(cx - 62, cx + 62), ylim=(cy - 55, cy + 55), aspect='equal', xticks=[], yticks=[]); a.set_title(f"{'今の線' if r == 0 else '案'}  {H[i]:%Y年%-m月%-d日%-H時}", fontsize=17)
    fig.suptitle('線がまたぐ2地点の気温差  赤 = 5 ℃以上、橙 = 1〜5 ℃、青 = 1 ℃未満(または逆)。黒 = 不連続線、紫 = 前線形成関数が1以上', fontsize=19); fig.tight_layout(rect=(0, 0, 1, .98)); fig.savefig(sys.argv[4], dpi=72, facecolor='white')
