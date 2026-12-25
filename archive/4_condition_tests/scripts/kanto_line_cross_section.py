"""説明用(2026-12-25、ユーザーの質問「線の引き方で気温を重視して、風は見ていないのは大丈夫か」): 前線ラインを直角に横切る向きに、気温と、暖気側から寒気側へ向かう風の成分がどう変わるかを、300事例の線のある時刻で平均する。
線は毎時の一番長い線。点ごとに −60〜60 km(正 = 暖かい側)で補間した場を読み、時刻ごとに平均(観測の範囲の外は除く)。風が一番急に変わる位置(時刻ごとの平均の断面で、±30 km の中)と線の距離も出す。
使い方(2_kanto_front/scripts で): PYTHONPATH=.:<このフォルダ> python3 <このファイル> <hourly.pkl> <stations.csv> <data> <間引き> <図.png>"""
import sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from kanto_ff_peak_vs_line import field, FL, THR, D, fi
X0 = np.arange(-60, 61, 5.)


def one(t):
    (F, V, U), _, _ = field(t); L = FL.lines(F, V, U, THR)
    if not L: return None
    m = L[0]; q, n = m['xy'], m['wn']; P = (q[:, None] + X0[None, :, None] * n[:, None])[:, :, ::-1]; T, v, u = (fi(Z)(P) for Z in (F, V, U)); w = -(u * n[:, None, 0] + v * n[:, None, 1]); s = np.hypot(u, v); ok = np.isfinite(T).sum(0) >= max(5, .3 * len(q)); a = lambda Z: np.where(ok, np.nanmean(Z, axis=0), np.nan); return a(T - T[:, [12]]), a(w), a(s)


if __name__ == '__main__':
    X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); X = X[X.excluded.isna()]; H = [t for e in X.itertuples() for t in pd.date_range(e.start, e.end, freq='h')][::int(sys.argv[4])]
    with Pool(4) as p: R = [r for r in p.imap_unordered(one, H, chunksize=8) if r]
    T, W, Sp = (np.array([r[i] for r in R]) for i in range(3)); print('時刻', len(R)); print(pd.DataFrame(dict(km=X0, 気温=np.nanmean(T, 0), 寒気側へ向かう風=np.nanmean(W, 0), 風速=np.nanmean(Sp, 0), 数=np.isfinite(T).sum(0))).round(2).to_string(index=False))
    mid = (X0[1:] + X0[:-1]) / 2; k = abs(mid) <= 30
    for nm, Z in (('気温', T), ('風', W)):
        d = np.diff(Z, axis=1)[:, k]; g = np.isfinite(d).all(1); x = mid[k][np.argmax(d[g], 1)]; print(nm, '一番急に変わる位置: 中央値', np.median(x), ' ±15 km 以内', f'{(abs(x) <= 15).mean():.0%}', ' 四分位', np.percentile(x, [25, 75]), g.sum())
    j = np.isfinite(W[:, [6, 18]]).all(1); print('暖気側30 km の風が寒気側30 km より強い(寒気側へ向かう成分)', f'{(W[j, 18] > W[j, 6]).mean():.0%}', ' 差の中央値', round(np.median(W[j, 18] - W[j, 6]), 1), j.sum())
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams['font.family'] = 'IPAGothic'; I, G = '#191919', '#666666'
    fig, ax = plt.subplots(2, 1, figsize=(10, 8.4), sharex=True); fig.subplots_adjust(left=.09, right=.97, top=.82, bottom=.09, hspace=.32)
    for a, Z, c, t in ((ax[0], T, '#f47230', '気温(線の上との差、℃)'), (ax[1], W, '#257de0', '暖気側から寒気側へ向かう風(m/s)')):
        a.plot(X0, np.nanmean(Z, 0), color=c, lw=3); a.axvline(0, color='#e0301e', lw=2.4); a.set_title(t, loc='left', fontsize=15, color=I); a.grid(axis='y', color='#e1e0d9', lw=.8); a.tick_params(labelsize=12, colors=G, length=0); a.set_xlim(-50, 50)
        for s in a.spines.values(): s.set_visible(False)
    lo, hi = ax[0].get_ylim(); ax[0].text(1.2, lo + .04 * (hi - lo), '前線ライン', color='#e0301e', fontsize=14); ax[0].text(-49, hi - .1 * (hi - lo), '← 寒気側', fontsize=15, color=I); ax[0].text(49, lo + .04 * (hi - lo), '暖気側 →', fontsize=15, color=I, ha='right'); ax[1].set_xlabel('前線ラインからの距離(km)', fontsize=13, color=G)
    fig.suptitle('気温と風は、どちらも前線ラインをはさんで変わっている', x=.03, y=.97, ha='left', fontsize=20, color=I); fig.text(.03, .885, f'300事例のうち{len(R)}時刻の平均', fontsize=13, color=G); fig.savefig(sys.argv[5], dpi=110, facecolor='white')
